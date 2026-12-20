import base64
import json
import re
import math
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from supabase import create_client
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from botcore import (
    ASSETS, BASIS_SIGMA, COINBASE, LATE_TAG, coin_of, EWMA_LAMBDA, HEADERS, KALSHI, LOG_EVERY_SECONDS,
    SETTLE_CHECK_SECONDS, SIGMA_FLOOR_1M, VOL_SCENARIOS,
    best_ask_and_size, contract_is_averaged, effective_min_edge, contract_is_verified, dollars,
    required_edge,
    estimate_yes_probability, fee_for_order, fee_per_contract, normalize_settings,
    num, parse_time, phi, size_contracts, trade_mode, trade_to_db,
)


# Plain-English settings-change helper. It lives here (not only in botcore.py) so the
# change log works even when botcore.py on GitHub is an older version.
def _log_pct(v, nd=0):
    return f"{v * 100:.{nd}f}%"


def _log_money(v):
    return f"${v:,.2f}"


LOG_SETTING_FORMATS = {
    "enabled": ("Allow worker to enter new trades", lambda v: "on" if v else "off"),
    "live_mode": ("Live trading (real money)", lambda v: "on" if v else "off"),
    "live_coins": ("Coins allowed to trade live", lambda v: ", ".join(v) if v else "none"),
    "model_weight": ("Model weight (vs market price)", lambda v: _log_pct(v)),
    "min_minutes_left": ("Minimum minutes left", lambda v: f"{v} min"),
    "max_spread": ("Maximum spread", lambda v: f"{v * 100:.0f}¢"),
    "risk_pct": ("Risk budget per trade (% of cash)", lambda v: f"{v}%"),
    "min_prob": ("Minimum win probability to enter", lambda v: _log_pct(v)),
    "max_price": ("Highest price to pay", lambda v: f"{v * 100:.0f}¢"),
    "autocal_enabled": ("Self-calibration", lambda v: "on" if v else "off"),
    "fat_tails": ("Fatter-tailed probability curve", lambda v: "on" if v else "off"),
    "late_enabled": ("Late high-confidence rule", lambda v: "on" if v else "off"),
    "late_minutes": ("Late rule: minutes left", lambda v: f"{v:g} min"),
    "late_prob": ("Late rule: probability needed", lambda v: _log_pct(v)),
    "late_require_profit": ("Late rule must have positive expected profit", lambda v: "on" if v else "off"),
    "edge_mid": ("Edge needed at a 50¢ contract", lambda v: _log_pct(v, 2)),
    "edge_drop": ("How fast the edge need shrinks as price rises", lambda v: f"{v:g}×"),
    "edge_floor": ("Lowest edge ever accepted", lambda v: _log_pct(v, 2)),
    "max_open": ("Maximum simultaneous positions", lambda v: str(v)),
    "paper_bankroll": ("Paper starting bankroll", _log_money),
    "paper_slippage": ("Paper price cushion", lambda v: f"{v * 100:.0f}¢"),
    "max_contracts_live": ("Hard max contracts per live order", lambda v: str(v)),
    "live_tif": ("Live time-in-force", lambda v: str(v)),
    "live_cross": ("Live: pay 1¢ over the ask to fill", lambda v: "on" if v else "off"),
    "daily_loss_limit": ("Daily live loss limit", _log_money),
    "shard_autofill": ("Auto-fill the crypto shard", lambda v: "on" if v else "off"),
    "shard_topup": ("Auto-fill: dollars per top-up", _log_money),
    "shard_low": ("Auto-fill: top up when crypto cash is below", _log_money),
    "shard_daily_cap": ("Auto-fill: most to move per day", _log_money),
}


def log_settings_changes(old, new):
    """Plain-English list of what differs between two settings dicts:
    [{"setting": label, "from": text, "to": text}, ...] (nothing if nothing changed)."""
    old, new = old or {}, new or {}
    out = []
    for key, (label, fmt) in LOG_SETTING_FORMATS.items():
        a, b = old.get(key), new.get(key)
        if a == b or b is None:
            continue
        try:
            out.append({"setting": label, "from": fmt(a) if a is not None else "—", "to": fmt(b)})
        except Exception:
            out.append({"setting": label, "from": str(a), "to": str(b)})
    old_b, new_b = old.get("basis_mult") or {}, new.get("basis_mult") or {}
    for coin in sorted(set(old_b) | set(new_b)):
        if old_b.get(coin) != new_b.get(coin) and new_b.get(coin) is not None:
            was = f"{old_b[coin]:g}×" if old_b.get(coin) is not None else "—"
            out.append({"setting": f"{coin} model uncertainty", "from": was, "to": f"{new_b[coin]:g}×"})
    return out


settings_changes = log_settings_changes

# ---------------------------- Page setup ------------------------------------
st.set_page_config(page_title="Crypto 15-Minute Edge", page_icon="🪙", layout="wide")
st_autorefresh(interval=5_000, key="btc_auto_refresh")

LOCAL_TZ = ZoneInfo("America/Chicago")  # display timezone (CST/CDT automatically)

# Model, fee and orderbook logic lives in botcore.py, shared with worker.py
# so the dashboard and the always-on worker can never disagree.
CALIB_FETCH_PER_RUN = 25   # outcome lookups per refresh when calibration is on

st.title("🪙 Crypto 15-Minute Edge")
st.caption(
    "5-second scanner · Paper + Live (separated) · Orderbook-aware fills · "
    "Market-shrunk probabilities · $50 daily live loss kill-switch"
)



_GREEN_BG, _GREEN_TX = "rgba(46, 160, 67, 0.18)", "#2ea043"
_RED_BG, _RED_TX = "rgba(229, 72, 77, 0.18)", "#e5484d"


def _signed_number(value):
    """A cell as a number if it is one ('+$3.79', '-0.68', 1.5), else None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return None if value != value else float(value)
    text = str(value).replace("$", "").replace(",", "").replace("\u2212", "-").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _pl_style(value):
    number = _signed_number(value)
    if number is None or number == 0:
        return ""
    bg, tx = (_GREEN_BG, _GREEN_TX) if number > 0 else (_RED_BG, _RED_TX)
    return f"background-color: {bg}; color: {tx}; font-weight: 600"


def _status_style(value):
    text = str(value).upper()
    if text == "WON":
        return f"background-color: {_GREEN_BG}; color: {_GREEN_TX}; font-weight: 600"
    if text == "LOST":
        return f"background-color: {_RED_BG}; color: {_RED_TX}; font-weight: 600"
    return ""


def money_md(value):
    """Dollar amount for markdown text: green when positive, red when negative."""
    color = "green" if value > 0 else ("red" if value < 0 else "gray")
    return f":{color}[{'+' if value > 0 else '-' if value < 0 else ''}${abs(value):,.2f}]"


def _tidy_number(v):
    """2-3 decimals, no trailing noise: 0.944 -> 0.944, 2.070 -> 2.07, -15.27 -> -15.27."""
    if v is None or v != v:
        return ""
    text = f"{v:,.3f}"
    return text[:-1] if text.endswith("0") else text


# Small coin icons (40px, embedded so the dashboard needs no outside image host).
COIN_ICONS = {
    "BTC": "data:image/png;base64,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",
    "ETH": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAYAAACM/rhtAAAJcElEQVR4Xs1Za4xdVRX+9t7n3HPv3Gln2umUtlCgUFraolCsDTaEEa1KKgYITLFaYxESQRI18QeJijPjK/rDPyQoiSUWA4F0rI8oQSRBUEBpQSrtVKClU6F02nmUmencuefec/ZZ5ttn7nRK72NM+MFKbu7jnLPXt9da31prr6swCxERtbkXunezsrz9y1392UC3fswmSYdIdBVglkGShaKQ53UlKEDpQcD2K+X/02j9bCkZ/cdDPctCXu/cKWZnJxKllDRSrxrdwMUqwLZ9d/AS4/nbRJKblMIqz8tBJEGSxBC+JNWnlILSHrT2oJRGHBchgv8opX9n42jHjh8uPFgBWlm7ltQBKKqzE7q3V9kvfvvI4mzQ8h0l2OYHzfk4KsLGNIZYEbcGMbm3VJFUsIpSEEAZ42Xh+TlEpYmCKOwIS2M/euTHFw50dorp7UXi7F5FqgMUSX9XSm7vGtqqTeannp9bUg7HkSQ2BqAVTVNtQUV4Z18QmhpItDZeJjsXcVQ8ltjyPQ/2tD88U997nzwLIOONsdHVJfooRu7zMvm7bRTC2nKsFMxpK1WX2Ao8Uy9ynHWtMRnP+FlE5cL9S9H29Z4elVR0z1z5DCu4GxwJJHtUndwV5ObdHYXj1toyA9prBI6W+8yGJgQZhYT2qircv/K4JtfO5ubdTV3USd3EUANgytTOXmiDkceCbMuNxcJwBKVMLXdWRGtgMkywbk2Amz7RhBUX+M6SlYisHgpKc23qoC7qpG5iAE6DnLZgR9czjlHNr564L5ubd0OxMBIppfyqq88QbtdaYE6Txq3X5TEZCi5b7mPRAg9RXB/kFON96qJO6iYGYpnePD90du40z/ZcG9/2veNbgqbWr4WFkXg24Cip9QQ3XJtHW4tBMRRkfIX1l2UctasR5iwiKOVTJ3UTA7EQk9sAydDTDbmze6I9Qmm/UmaBtWUypSpLz7CeAkplwbJzPdz71fnwDHBiJMa+g2XMyWs8sydE35tlF5ONgJLlxmSUiB32EVz2QHfzUFc3lD6wBorppJwUujPZue3WluxswM2ULZua4c+gEIHHseDKVRkH1NYkzGmhTuomBmIhJmJzjLnjBwPLxGb6BBIgsaoRWylGA6cmBRuvyuH2m+Y41tLdx4dj9B0qw/OUczUt+OxL4ays6DKoNqKgSsqU12y/d3G/c6NE+o4g25ITy73W414qvKMcAQtaNW7ZmK/qvor7L70wg6WLPJSjxoRxlcHaxGGJ9B0uxjt/9lYuAW6OypPueyPWVgAy9m75VB4tc7QDWGtb7Ac+uiaAbxrH4ZRoYiEmYtPNo9n1WnsrbRzOihh0I5n6oRUZXPOR3LRrnSemagDf+ZGgoxhY1G6wZnkGpUigG7QnLhbjUIjJYVOQT7IrAVytbCiMNd9T+MKm/IzWIAVTsSIJwxitAI4iweUrfcyfqxFZNG6hIAkxEZuGkvVpHW/YeTmlhaLg0xtyuHCJP209AgtLgrePx9jTV8Lr/40xWRQH1PPSRJ4LNNatDpAk3E0jOzAcXIOznsnhItfPibBDqfmkC/oIWLLQuKTsAtYxOcGxwRgnRqyz2MSk4Mg7MYZOWiyYZ3DuQuPilMCWn+/j0NsR+t+J67KaWIiJ2DwI2tlsNuYumSvYuqkZTVmF4VGLgaEYJ8cSl/O0UU4prUzL0VDvDFoMDFu0tWgsaTc4p83DhiuyGBguOKvWJhadHDOQ2z3XprtgqQ2xUs6uXhvg4vN97NkfYryQhgWrh++n3UuFHJXYI1B+Hn43ca/mphgXL/Xx4RUZvLS/5J6rXmGUYk9GbF6jaKiw06M7CwlefDVEU06laWPq4VplrPK7mSr9rNn/fqPsPMFE3qj8uTDiASeNvdq38wp3e+BwhMf+XMBr/RFYqclmZ7UGRx8uz/RSjgXHhmLn+voh5bpmd/jyoDCktNeaxLUfcpWjLC6X5XMKTzxXxP6DETZcEbgqYRNxleW94g4rmrlQMDKaYGQswdJFxtXnw0cjnhuqOpAb1saDiB1itjqcnr5UzTxYseBrRyJ0rMuh+655Li57/1LAky8UcaogyAXsOU5bk9dpWJLo8NHYVZ6OdVmX3Ml4BlhtkqiEmBw2iNqddlb1/cTFrBX8Yuc4LjrPw0++OR9f+lyzy30PPz6B3ftKSKwg8JmxgYmCoP9YjJFRi1XLfNy8MY+1l2bw/Cshxk4lLi7rBJU7rjpst9072KGNeUa4eoMUSqswUV++IoN7vtLq3MN0s+upAp7eXXR5j73hG0ciR4jzzvHcMWDxAuMY/fzeEl4+UEIuW+/MkvJSaaMSaz+uWJCbx4JXPC+3Mo6KPBzVbRhccp4QbL0+j+s70oRNeb0/wmNPTrhW65w2gysvDXDJBWmTyEg7ejzGEy9MwjQoxmxcPT+n47j4+kRLaa3u/db5RQ3s8jNN1NOwHjPf5ZsUfvNUAQffSpnBpLtymY+uO+fhrlvnYtPVOaxezoMTXAWZLCV4bi8P+rXjboYkxEJMU9gA5SfbS+FYUZmZJb620AisFL/cNe5Oc7QqwVDWrsy4isLaTGEif2FvCaOnEve5fkoSIQaHxU+2uzzI2Qs7V7HRjiCYq0VkSlVtIbhsRuHtAYtHHp84o5OZLMl0biTQvjcjHHormlVHTd0Og412EBOx6dV94Ioqo/Pd5XB8yJjATI0p6gp77+a8wtO7Q8dM2t7teMq6bPcHT1q8uK80ndDrSXpoCgwxEAsxEZvmyKFzc69+oGfOYCLxN7xMjmHdMBYd1aYs+es/nsLAUGp4Ak9dLvj7v0LXC/J7I6FO6iYGYiEmYnOP9vZuth1df/V+9f1Fj5YmR3+ezbd5IlKlNpwpBMh+b6Io2P7b8bQCqLQE7tlfwvER6yzZqBRSF3VSNzEQCzFR24xaI6pzZ3ommdM3siuba531dIHuHZsQfP66PD57TQ4P/2kCf3s5nFVDQHC5fJsfFkf/cGpN283OYJtPj+POKIbTw6NuBJ46+WiQbb0xLAwzg3PgU9dRlYPT9dc0uaTNI2k91jLmWBmz+QWmFI7+Ppb5Wx7qhuP+zMnr+z5+Y2PA8VvtbuXM8VtcLtx/Xp3x2wd+gFndbTzMKg6VxHACOhm+u65cLt6vlClkm+Z7LEUpXTgCFg4ep7vClBD8xQn7bBfsfIbPcg2uxTW5NnVMDZH/jxHwDPkAD9FPy6z+hoAsFEj6NwRUAVDvy98Q/wOSOF4okoFcmAAAAABJRU5ErkJggg==",
    "XRP": "data:image/png;base64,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",
    "SOL": "data:image/png;base64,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",
    "DOGE": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAYAAACM/rhtAAAH9klEQVR4Xs1ZfYhcVxX/3Y83b752d8xm89UKbsBaTRHrxpiW4qYEwYriR52ljRUiCGoLWqEgKJiJ2D/8rxYjCoILthvYIbXiH62W2KwpSdw0tNhuNEnNptq0MZtsZjPf8967R859M5PJ7r6Z3VZwD7zM8mbuPb977jm/87s3AiswIgjks1KM5QP++Yu/GY0nEtW7AkGjxqOdQmKYgA0EpPh7AZQFcJkMZqUjTigSU9Vq4vi9X5+q8fc0mVXI5o0QoF7uRa8fTE5m1VgT2JGnP/lBV5m9AehLAuLD8Zhg8PADQmDI/m0BCkBJAa2E/bvWIBDo7wrid/VAju/66l/P8e86546ySIAEiPxkVjK45347sjnjyh8C2JuKq1StYVBvGIAoIAsBwv5rg2eNmmDJLkEI5cYk4jGJci0oAxgv1M3j933t1DsMMjuWNwLLR3NZgHZLw0jQSxPbH3Ic8VM3JreUKgHIkA8hJAB+VmMGREZIodNJxQt82/Po+/fsefmpTn+LJ1wC0K5XgPbtg/z07Z94MpmQj3C0PM/4gFBC9E6Lbka826DAcaTmqFaq5sAL/zj5nf37YVq+O8ffBLC1kiPjo66brBzsS6ovFq57AQm7g6uNWHeggBFElOl3VLESPFuvJB/ctXeq3tq51uA2QAaXz2ctiM3+7KFMn/7CtaLvCcDp7uq9GQHe+/q0Uyj6v39HD9/Ps2U7KrwdlSO5UVutGxvnn+wNztbFCp7exgHgQLBP9s0YGMtNEWyV+18mRh5MJ/VEueJzvumo6YksHfYwphhl64lgK77H78lPJbUuVfw9n9pz6mALk+BiyOVAx565a0g0vNeFEus9n6hbzikn1SzkCCOCMR78RhEmqEHqBJSKd10Y56SjhaCArlDMuePuLx+fy+Ug9LZtWSFE3hydaOT6087QQtHzhYiKnqU0fHT3r+CmtgBkQla2FHbjk0nQ+BXUym+jcOllXJ79A8qFN6Dd/shIckCYKQb6nKHrpUZOCDw8OZmVtkimJncMa2NmAOEGhthlBIGHALd//lm4qc299rhtfqOEf732S7x1ehxSJ5sLWmrMP0oK/qj7Um4bHZuetUUi/eAbfSmdMIFhRu/Z/oj80AkZePUCytfOolL4p41SZeE86pX/tL0TGehYGltHHrNP4JUj04N9MwbGwpgs5Ryb3JnwPe+VuKs+VG8Y071DhBEc+dwhxNO3WhAXzxzE2eM/QiyxDmQC5nIolYCb2oQNw5/FltsegFQxkPEhpMbM1KO48uafoGP9UTlp3JiUtXpwRjvOndL3/B1KSQbHifQuybiDciiA7xVRmj+Ncyd+jNf+/C34jevtXB3+2HdtkYVMsOxmScbCmBgbc8BubuJ2L961dXKitFFWOgE3uRFX3zqC2VeesO/IGCQHhpHZtBOBV2krjCVGZEJM2C2FpB3cBFdmnCWLV918t4i3eb3GNBCLD+LyhedRL1+CkMy/hHW33NPM4+h0t41Z0g5JwNYg4A5uFUpXY4fGZ815Y0FcMEwp/P7GY1uqNSZqv15A8errrTdIZW6z3GhpatlqFjLEhK1aQAyx2FwSmA5jqRD4NWz9+GNIr7sdTnx9+9v179+N5GeehlAOwDUmJLz6Nbwx/bgdI6S00ayVLrbHuIkhaJ2ECeq2qBZLQcZiMUEMaZbpzR3uQi8sO31kNo4gPbjtJmUZT222T6f5Xgkh17ciTfZdy5SThJAOKKhFORWMibFF9tulJmzrIuPZKIUrD2uLKSRsJKzDeUsXIsl4tabtAUcgEwrJKIVtIFUC507+BNpJ4yOjT8BNbrK+Ll94Dhde/Tmc+ADAPNiMNvdgK7zt9gg7rmVcwbzQLtqX25kQhLIm0JySMsNJ2SsPq8V/20ltFJvG+Vaan0EsMRgSdVgalpxD43kl4ulb2mPq1Tn4fgVKxvgwtSSovCY+dAXGzHEzPq/49BVVUh3GTpnfOgPNuaZ00lalVS32022Psq3OHUDf4B1twOXCWRi/GqbKsslEJsSE85KMmJbdQtdpnAdLqKH5jt9zPtrPkF6kjKFRu4oNH7jPtr4wwgLzF19aVERLjTFZbBA4zMfI7gJvNcaAAwR+1YqGwVt3YfjOR+07ppzKwiwKl07YSm6dTZeYEDLEhMNaO3ra97wzKxMLUcZ51HyEguY2t4xY4CSfffVnVtGsUCxM67vHTlSPTowcirvyB/V6YFYWySYYIrt9mQ0jYa9tFgSLAe7DtkSaKcFKhvXglTdfgI71Ratr7sOulPVGcIixWR40Wv26WPa/J5Vkwcpyv6smDEk47MGOm7FPlNlW1yFYQyUT1eLAKkYWy36VMfGcmg8no2P52aMTI+P9af1tlvxNBJHG8kkxr/0PJX8z3EE6qfX1kjc++sD0LGPTMzN5zlVx7JlYrlz2vuI4kg9NrKyX4QBueQZ/O/zNVR+aOMrdToP20ORIVS77c9KN5RhTLpfn3bxxy7Qmj52tfXxx36i+d/+UP/XUyIF1A87D3W8Veh5b2qS8EmvdLswveL8YfejUIy0sPHbNX32s+cujmwqhdSXLV7V/PH3y/oVScCCV0srRQhKR31Q878lstyTyeU6em32wr9b18OJr4TV/gbmsnLCrEGF18w3ofM1sr9bNAaVEeaDP4YvHcBxfAZM937R6Xbs6wkjZW1WrwXgMj+U5eC6ek+dmH03OX/bk1rMc1+wleqf9P/8b4r8XPt/pmJ4BFQAAAABJRU5ErkJggg==",
    "HYPE": "data:image/png;base64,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",
    "BNB": "data:image/png;base64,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",
    "ZEC": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAYAAACM/rhtAAAABmJLR0QA/wD/AP+gvaeTAAAB/ElEQVRYhe2XP0wTURzHv99XqKWR8K9hgZWYiLOLi0bOBVsGDAkhAVcHVkwwODioMXEyymQ0bjKUlGqMsbrLSggLKwstoDFpuKS+n2v77qh5967JDfcZf9/e93373n17PSAlJaUrjMOkUbm9AvK94bxSKNY+uHorV4Nek/iAfbYXnG7NDKn8pY4v1vrr583PCZj/9Wl2pH2mm74eXaj97mlAncO+1v5ExzDkTqbIZkv8zY5hDkcAJm3WS/wRpwFdSXxA65IA8hRQgxfLWoFcAzAcFPnKdrVYniTt1KveE4pshEjlsWLtHgmx8YuwgxdTr3glijwKCMReK6uWbcMhzh2sV25docr8hGDIkM60ZK6Pz309jOIbyw7WKzcGyUw5JJxW0EuFuVqkcIijxSIgOfAOwNWgyvXR0o8vLv7OAU+r3gaA+YAgsj1W/PbC1d8p4EnVuyOQxyHSAfuz96OUwiRySY6r3pQS2Q35vXMqhUmkkhxv3bysRMoh4ZxLYWJ9xCIgc31vAVwLqu6lCDjaXtDY8R4C8tycC9Ag8RLCLved/lMofX9js16UZ/Fq2JRAAYJn6NoLHgGwCpj4fzNpQFcSH9C6JOoc04HXTn2+CPB1+0zIB/3Mfmyf6aavex4w7L22seM1zfYS0hy++/nM1t8k8Uec+IApKSn/4R+vfZalrKTN4wAAAABJRU5ErkJggg==",
    "NEAR": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAoCAYAAACM/rhtAAAABmJLR0QA/wD/AP+gvaeTAAADmklEQVRYhe2YTWhcVRTHf+fNJH4g2sybibHWwVZU3KkLcWG1WBTcWNqFXQQTaGwzM/lArIqiYMFuSg1tk3RmnhFx46KtX7gpSLEVVFBXhbaLWqhBbDOZj0pSlcbMPS4mE2Ymb+K8eRM3zn93//fcc35w33n3vgdttdXWqhJXV1XIp/uBIdCHQOYR0oQy7yL7jO+qBSeKMYeBrajmsRjHThxuHDCXegvY7xI9hh1/1Rdcfvx2NPgTyAM1uV/Bjh+qDbfqpBlydZW9ZFO9vgBNx9gKOACjI27h9QB76hYQpsg6jzYFV0g+hzDgnlfu9QLovvUl3YKYz5lJdXuDc+7AiLNKble/HuC/KUpAP0WPdza8wpgJ4B6vhRoHVM5WjUWeIJ97r6G12eTzwItLo1ngw9YDwkGEsWpLRsin3Z+psuYmbUScpVEGi60oX68FIIQyr6OcrPJUJ8mlHqu75oZ1dKnpZhB5mlD8nJeS3gBln6FDe4FLFe7NwBdkJ9aviM+ltyGyE/gVYzZjxy54qtdUk6xLXMNiO3C9wr0LAseqmmbOCYNOAb8QDD5F99Al13wtBwRK2yT9gC57paY5sjz+S+8GLhAobmHd7stN1fHxmoFw7DO09jiUGNnkHgDujJ0lHN9C1/B00zV8AZYg3wE+qWaUSWaTm33lrZA/QBFFO3eBnK9wO7DkOPmpDb7pfAMCRAbm0cUdIL9XuD3o4gl+Hr/Jb3r/gACR4YtIcSdQrHAfpyv4vt/UrQEEsIe+At6uNqWPXNL96tag/AFmnPvIpb4jm3ywBBk7gOqxGshDzKaf/O8BM8lNBMxpIIq1eLXEIkrxtoGai0UHlp4gf9TzTaZ5wIITxeIUsAFL92CPzi3P9fT9QbC4DchWrOiGwJdccW5de8CCE6VYPIPIRkSmCCVOrojpGp7GsnYAC8ue6sN0Gs9N4w2w4ERRcxqRjcA0LLxWNzY0+C1QO99LPvny2gBaPIIx36BsKp3B+lLV1ropHB8HPqryVA4i9LceUNkLlD9sUoQTpxpad+3vGOgPFU4QeKb1gGWpXkY732g4/v7RG2hgO/Cb51qrAGod34DsIjIw76lKZPAqYl6oapoGa9YDrHdFmiQSP+MJrix76HtEVztVrriZ7oCiR1zccyxYbzYFV5ad+ABIuk/qROOApR85I6AXgRngY9R6lvWDf/oCBLDtUZD9S98114EfgT7CiQO+c7fV1v9R/wAZCxD4qDCFdQAAAABJRU5ErkJggg==",
}


# Chart colours that follow each coin's logo (XRP's is black and white: charcoal here).
COIN_COLORS = {"BTC": "#F7931A", "ETH": "#627EEA", "XRP": "#23292F",
               "SOL": "#14C98A", "DOGE": "#C2A633", "HYPE": "#80F4CE", "BNB": "#F0B90B",
               "ZEC": "#F4B728", "NEAR": "#00C08B"}


def coin_scale(coins):
    """Altair colour scale for a list of coins, in that order."""
    return alt.Scale(domain=list(coins),
                     range=[COIN_COLORS.get(c, "#888888") for c in coins])


def show_df_logos(frame, coin_col="Coin"):
    """show_df with a small coin logo column in front (plain table if Streamlit is too old)."""
    shown = frame.copy()
    shown.insert(0, "Logo", shown[coin_col].map(COIN_ICONS))
    try:
        cfg = {"Logo": st.column_config.ImageColumn(" ", width="small")}
    except Exception:
        cfg = None
    show_df(shown, column_config=cfg)


_UPDOWN_COLS = {"side", "best side", "signal"}


def _up_down_labels(frame):
    """Kalshi's own screens say Up / Down for these markets. The bot and database keep YES / NO
    (YES = finishes at or above the strike = Up); only the dashboard tables are relabelled."""
    cols = [c for c in frame.columns if str(c).strip().lower() in _UPDOWN_COLS
            and not pd.api.types.is_numeric_dtype(frame[c])
            and not str(frame[c].dtype).startswith("datetime")]
    if not cols:
        return frame
    out = frame.copy()
    for c in cols:
        out[c] = out[c].map(
            lambda v: re.sub(r"\bNO\b(?! TRADE)", "DOWN", re.sub(r"\bYES\b", "UP", v))
            if isinstance(v, str) else v)
    return out


def show_df(frame, column_config=None):
    """st.dataframe at full width. `use_container_width` is deprecated in newer
    Streamlit, `width="stretch"` does not exist in older versions: support both.
    Profit/loss columns are tinted green (gain) or red (loss), WON/LOST statuses likewise.
    Real datetime columns (Chicago time) are shown as 12-hour text but still sort by
    the actual time, not alphabetically."""
    frame = _up_down_labels(frame)
    shown = frame
    try:
        pl_cols = [c for c in frame.columns
                   if any(k in str(c).lower() for k in ("p/l", "profit", "pnl"))]
        status_cols = [c for c in frame.columns if str(c).lower() == "status"]
        dt_cols = [c for c in frame.columns if str(frame[c].dtype).startswith("datetime64")]
        # fractions the database stores as 0.016: show them as 1.6%
        pct_cols = [c for c in frame.columns if str(c) in ("estimated_edge", "model_probability", "Win prob", "Edge")
                    and pd.api.types.is_numeric_dtype(frame[c])]
        if pl_cols or status_cols or dt_cols or pct_cols:
            styler = frame.style
            paint = getattr(styler, "map", None) or styler.applymap
            if pl_cols:
                styler = paint(_pl_style, subset=pl_cols)
                paint = getattr(styler, "map", None) or styler.applymap
            if status_cols:
                styler = paint(_status_style, subset=status_cols)
            formats = {c: (lambda v: "" if v is None or v != v else v.strftime("%Y-%m-%d %I:%M:%S %p"))
                       for c in dt_cols}
            for c in pct_cols:
                formats[c] = lambda v: "" if v is None or v != v else f"{v:.1%}"
            for c in frame.columns:  # Styler would show 6 decimals everywhere: keep numbers tidy
                if c in formats or not pd.api.types.is_numeric_dtype(frame[c]) \
                        or pd.api.types.is_bool_dtype(frame[c]):
                    continue
                values = frame[c].dropna()
                if len(values) and (values == values.round()).all() and not any(
                        k in str(c).lower() for k in ("p/l", "profit", "$", "price", "fee")):
                    formats[c] = lambda v: "" if v is None or v != v else f"{v:,.0f}"
                else:
                    formats[c] = _tidy_number
            styler = styler.format(formats, na_rep="")
            shown = styler
    except Exception:
        shown = frame
    extra = {"column_config": column_config} if column_config else {}
    try:
        st.dataframe(shown, width="stretch", hide_index=True, **extra)
    except TypeError:
        try:
            st.dataframe(shown, use_container_width=True, hide_index=True, **extra)
        except Exception:        # an older Streamlit without column_config: plain table
            st.dataframe(shown, use_container_width=True, hide_index=True)


# ---------------------------- Supabase --------------------------------------
@st.cache_resource
def get_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


try:
    supabase = get_supabase()
    supabase_connected = True
    supabase_error = None
except Exception as exc:
    supabase = None
    supabase_connected = False
    supabase_error = str(exc)


def db_insert(table, row):
    if not supabase:
        return False
    try:
        supabase.table(table).insert(row).execute()
        return True
    except Exception as exc:
        st.warning(f"Supabase could not save to {table}: {exc}")
        return False


def db_insert_trade(trade):
    """Insert doubles as an order lock: a unique index on open trades stops
    duplicate entries (e.g. two browser tabs) before any order is sent."""
    if not supabase:
        return False
    try:
        supabase.table("paper_trades").insert(trade_to_db(trade)).execute()
        return True
    except Exception as exc:
        message = str(exc).lower()
        if "23505" in message or "duplicate key" in message or "unique constraint" in message:
            st.info(
                f"Skipped duplicate: {trade['ticker']} {trade['side']} already open."
            )
            return False
        st.warning(f"Supabase could not save trade: {exc}")
        return False


def db_delete_trade(trade_id):
    if not supabase:
        return False
    try:
        supabase.table("paper_trades").delete().eq("trade_id", trade_id).execute()
        return True
    except Exception as exc:
        st.warning(f"Supabase could not remove trade {trade_id}: {exc}")
        return False


def db_update_trade(trade):
    if not supabase:
        return False
    payload = {
        "status": trade.get("status", "OPEN"),
        "exchange_status": trade.get("exchange_status"),
        "last_settlement_check": trade.get("last_settlement_check"),
        "payout": trade.get("payout"),
        "pnl": trade.get("pnl", 0.0),
        "settled_at": trade.get("settled_at"),
        "kalshi_order_id": trade.get("kalshi_order_id"),
        "client_order_id": trade.get("client_order_id"),
        "fill_count": trade.get("fill_count"),
        "remaining_count": trade.get("remaining_count"),
        "mode": trade.get("mode", "PAPER"),
        "contracts": int(trade.get("contracts", 0) or 0),
        "estimated_fee": trade.get("estimated_fee"),
        "total_cost": trade.get("total_cost"),
    }
    try:
        supabase.table("paper_trades").update(payload).eq(
            "trade_id", trade["trade_id"]
        ).execute()
        return True
    except Exception as exc:
        st.warning(f"Supabase could not update trade {trade.get('trade_id')}: {exc}")
        return False


def db_fetch_all(build_query, page=1000, max_rows=10000):
    """Supabase/PostgREST returns at most ~1000 rows per request, so a plain
    .limit(6000) silently truncates. Page through with .range()."""
    rows = []
    start = 0
    while start < max_rows:
        batch = build_query().range(start, start + page - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < page:
            break
        start += page
    return rows


@st.cache_data(ttl=20, show_spinner=False)
def load_edge_history(hours: int, coin: str = "BTC"):
    """Logged best-edge samples for the last `hours` (the worker, or this page
    when no worker is running, writes one per market every ~30 seconds)."""
    if not supabase:
        return [], "Supabase is not connected."
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    pattern = "KX%15M-%" if coin == "*" else f"KX{coin}15M-%"   # "*" = every coin
    base_cols = "recorded_at,ticker,minutes_left,best_edge,signal,chosen_side"
    last_error = None
    for cols in (base_cols + ",best_prob", base_cols):   # older tables lack best_prob
        try:
            rows = db_fetch_all(
                lambda cols=cols: supabase.table("prediction_signals")
                .select(cols)
                .like("ticker", pattern)
                .gte("recorded_at", since)
                .order("recorded_at", desc=False),
                max_rows=20000 if coin in ("BTC", "ETH", "XRP", "SOL", "DOGE") else 8000,
            )
            return rows, None
        except Exception as exc:
            last_error = str(exc)[:200]
    return [], last_error


def edge_history_frame(rows):
    """One point per 30-second bucket: the best edge among the markets being
    scanned, with time converted to Chicago wall-clock time."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    stamp = "recorded_at" if "recorded_at" in df.columns else "created_at"
    if stamp not in df.columns or "best_edge" not in df.columns:
        return pd.DataFrame()
    df["time"] = pd.to_datetime(df[stamp], utc=True, errors="coerce")
    df["edge"] = pd.to_numeric(df["best_edge"], errors="coerce")
    df = df.dropna(subset=["time", "edge"])
    if df.empty:
        return df
    df["time"] = df["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    df["bucket"] = df["time"].dt.floor("30s")
    best = df.loc[df.groupby("bucket")["edge"].idxmax()].sort_values("time").copy()
    best["is_buy"] = best["signal"].astype(str).str.startswith("BUY")
    best["Time"] = best["time"].dt.strftime("%I:%M:%S %p")
    best["Edge %"] = (best["edge"] * 100).round(2)
    best["Min left"] = pd.to_numeric(best["minutes_left"], errors="coerce").round(1)
    if "best_prob" in best.columns:
        best["best_prob"] = pd.to_numeric(best["best_prob"], errors="coerce")
        best["Win prob"] = best["best_prob"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "—")
    else:
        best["best_prob"] = float("nan")
        best["Win prob"] = "—"
    return best


def _price_from_edge(prob, edge):
    """Price paid (including slippage) implied by a sample's win probability and edge:
    edge = prob - price - fee(price). Solved by bisection (monotonic in price)."""
    target = prob - edge
    lo, hi = 0.001, 0.999
    for _ in range(40):
        mid = (lo + hi) / 2
        if mid + fee_per_contract(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sliding_active(edge_cfg, live):
    """The sliding scale decides every trade now."""
    return True


def mark_edge_hits(frame, edge_cfg, live):
    """Adds: price (price paid), needed (the minimum edge that applied to the sample),
    margin (edge minus needed) and is_hit (margin >= 0). Samples recorded before win
    probabilities were saved fall back to the fixed minimum."""
    frame = frame.copy()
    fixed = float(edge_cfg["min_edge"])
    sliding = sliding_active(edge_cfg, live)
    prices, needed = [], []
    for p, e in zip(frame["best_prob"], frame["edge"]):
        if sliding and pd.notna(p):
            price = _price_from_edge(float(p), float(e))
            prices.append(price)
            needed.append(required_edge(edge_cfg["edge_mid"], edge_cfg["edge_drop"],
                                         edge_cfg["edge_floor"], price))
        else:
            prices.append(float("nan"))
            needed.append(fixed)
    frame["price"] = prices
    frame["needed"] = needed
    frame["margin"] = frame["edge"] - frame["needed"]
    # a sample priced above the highest-price cap can never enter, so leave it out
    over_cap = frame["price"] > float(edge_cfg.get("max_price", 0.99)) + 1e-9
    frame.loc[over_cap, "margin"] = float("nan")
    frame["is_hit"] = frame["margin"] >= 0
    frame["Needed %"] = (frame["needed"] * 100).round(2)
    return frame


def show_chart(chart):
    """st.altair_chart at full width, across old and new Streamlit versions."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def _edge_chart(frame, threshold, height, show_fixed=True):
    base = alt.Chart(frame).encode(x=alt.X("time:T", title="Chicago time"))
    tooltip = ["Time", "ticker", "Min left", "Edge %", "Needed %", "Win prob", "signal"]
    line = base.mark_line(color="#4c78a8").encode(
        y=alt.Y("edge:Q", title="Best edge after fees", axis=alt.Axis(format="%")),
        tooltip=tooltip,
    )
    hits = base.mark_point(filled=True, size=90, color="#2e9d4f").encode(
        y="edge:Q", tooltip=tooltip,
    ).transform_filter("datum.is_hit")
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        color="#888888", opacity=0.5).encode(y="y:Q")
    layers = [zero, line, hits]
    if show_fixed:
        layers.append(alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
            strokeDash=[6, 4], color="#d1495b").encode(y="y:Q"))
    return alt.layer(*layers).properties(height=height)


def _edge_overlay_chart(frame, threshold, height, show_fixed=True):
    """Every coin as its own coloured line on one chart."""
    coins = [c for c in ASSETS if c in set(frame["coin"])]
    color = alt.Color("coin:N", title="Coin", sort=coins, scale=coin_scale(coins))
    base = alt.Chart(frame).encode(x=alt.X("time:T", title="Chicago time"))
    tooltip = ["coin", "Time", "ticker", "Min left", "Edge %", "Needed %", "Win prob", "signal"]
    lines = base.mark_line(opacity=0.85).encode(
        y=alt.Y("edge:Q", title="Best edge after fees", axis=alt.Axis(format="%")),
        color=color, tooltip=tooltip,
    )
    hits = base.mark_point(filled=True, size=90, stroke="#222222", strokeWidth=1).encode(
        y="edge:Q", color=color, tooltip=tooltip,
    ).transform_filter("datum.is_hit")
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        color="#888888", opacity=0.5).encode(y="y:Q")
    layers = [zero, lines, hits]
    if show_fixed:
        layers.append(alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
            strokeDash=[6, 4], color="#d1495b").encode(y="y:Q"))
    return alt.layer(*layers).properties(height=height)


def _edge_legend(edge_cfg, live):
    """What the dots mean."""
    return ("Each sample has its own bar, set by the price (cheap contracts need much "
            "more edge, expensive ones far less), so there's no single line. Dots = "
            "samples that cleared their own bar; samples saved before win probabilities "
            "were recorded are judged against a 3% bar. ")


def render_edge_margin(frame, edge_cfg, live):
    """Focused chart for the sliding scale: how far each sample was from entering
    (edge minus the edge needed at its price). Zero or above = it would enter."""
    if not sliding_active(edge_cfg, live) or "margin" not in frame.columns:
        return
    close = frame[frame["price"].notna() & (frame["margin"] >= -0.02)].copy()
    st.markdown("**How close to entering**")
    if close.empty:
        st.caption("No samples within 2 points of entering in this window yet. Win "
                   "probabilities are saved only for samples recorded since the database "
                   "column was added.")
        return
    coins = [c for c in ASSETS if c in set(close["coin"])]
    tooltip = ["coin", "Time", "ticker", "Min left", "Edge %", "Needed %", "Win prob", "signal"]
    span = [frame["time"].min().isoformat(), frame["time"].max().isoformat()]
    base = alt.Chart(close).encode(
        x=alt.X("time:T", title="Chicago time", scale=alt.Scale(domain=span)))
    pts = base.mark_point(filled=True, size=80, opacity=0.9).encode(
        y=alt.Y("margin:Q", title="Edge minus edge needed", axis=alt.Axis(format="%")),
        color=alt.Color("coin:N", title="Coin", sort=coins, scale=coin_scale(coins)),
        shape=alt.condition("datum.is_hit", alt.value("circle"), alt.value("cross")),
        tooltip=tooltip,
    )
    entry = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        color="#2e9d4f", strokeDash=[6, 4]).encode(y="y:Q")
    show_chart(alt.layer(entry, pts).properties(height=200))
    hits = int(close["is_hit"].sum())
    st.caption(
        "Green dashed line = the entry line: a point on or above it cleared its own "
        f"bar ({hits} of the {len(close)} samples shown). Crosses are within 2 points of "
        "it, so the closer a cross sits to the line, the closer the bot was to entering."
    )


def render_edge_plot(edge_cfg, live=False):
    threshold = float(edge_cfg["min_edge"])
    show_fixed = not sliding_active(edge_cfg, live)
    st.subheader("Edge over time")
    pick = st.columns([1, 3])
    ONE = "All coins (one chart)"
    choices = [ONE] + list(ASSETS)
    if st.session_state.get("edge_coin") not in choices:
        st.session_state.pop("edge_coin", None)   # e.g. an older saved choice
    choice = pick[0].selectbox(
        "Coin", choices, index=0, key="edge_coin",
        help="One coin, or every coin as lines on a single chart.",
    )
    window = pick[1].radio(
        "Window", ["1 hour", "3 hours", "12 hours"], horizontal=True,
        key="edge_window",
    )
    hours = {"1 hour": 1, "3 hours": 3, "12 hours": 12}[window]
    show_all = choice == ONE
    rows, error = load_edge_history(hours, "*" if show_all else choice)
    if error:
        st.warning(f"Could not load the edge history: {error}")
        return

    if choice == ONE:
        frames = []
        for coin in ASSETS:
            frame = edge_history_frame([r for r in rows if coin_of(r.get("ticker")) == coin])
            if not frame.empty:
                frames.append(mark_edge_hits(frame, edge_cfg, live).assign(coin=coin))
        if not frames:
            st.info("No logged signals in this window yet. Points appear every ~30 seconds.")
            return
        combined = pd.concat(frames, ignore_index=True)
        show_chart(_edge_overlay_chart(combined, threshold, 340, show_fixed))
        parts = [f"{f['coin'].iloc[0]}: best {f['edge'].max():.1%}, "
                 f"{int(f['is_hit'].sum())} of {len(f)} cleared" for f in frames]
        st.caption(
            _edge_legend(edge_cfg, live) + " · ".join(parts)
            + ". BTC samples every ~30 seconds, the other coins about every minute."
        )
        render_edge_margin(combined, edge_cfg, live)
        return

    frame = edge_history_frame(rows)
    if frame.empty:
        st.info("No logged signals in this window yet. Points appear every ~30 seconds.")
        return
    frame = mark_edge_hits(frame, edge_cfg, live)
    show_chart(_edge_chart(frame, threshold, 280, show_fixed))
    hits = int(frame["is_hit"].sum())
    st.caption(
        _edge_legend(edge_cfg, live)
        + f"In this window: {hits} of {len(frame)} samples ({hits / len(frame):.0%}) cleared; "
        f"best edge {frame['edge'].max():.1%}. One point per 30 seconds, using the best of "
        "the markets being scanned."
    )
    render_edge_margin(frame.assign(coin=choice), edge_cfg, live)


@st.cache_data(ttl=10, show_spinner=False)
def load_edge_events():
    """Moments the edge cleared the threshold, as recorded by the worker."""
    value = load_bot_state("edge_events")
    if isinstance(value, dict) and isinstance(value.get("events"), list):
        return value["events"]
    return []


def edge_events_frame(events, limit=40):
    rows = []
    for ev in reversed(events[-limit:]):  # newest first
        stamp = parse_time(ev.get("t"))
        when = local_dt(stamp)
        edge = ev.get("edge")
        prob = ev.get("prob")  # older events were saved without it
        rows.append({
            "Time (Chicago)": when,
            "Coin": coin_of(ev.get("ticker")) or "",
            "Market": str(ev.get("ticker", "")).split("-", 1)[-1],
            "Side": ev.get("side", ""),
            "Win prob": f"{prob:.0%}" if isinstance(prob, (int, float)) else "—",
            "Edge": f"{edge:.1%}" if isinstance(edge, (int, float)) else "",
            "Mode": ev.get("mode", ""),
            "Result": "✅ Order placed" if ev.get("outcome") == "PLACED" else "⛔ Not placed",
            "Details / reason": ev.get("detail", ""),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=5, show_spinner=False)
def load_other_signals():
    """Latest signals the worker published for the non-BTC coins."""
    if not supabase:
        return {}
    try:
        rows = (supabase.table("bot_state").select("key,value")
                .like("key", "signals_%").execute().data or [])
        return {r["key"][len("signals_"):]: r["value"] for r in rows
                if isinstance(r.get("value"), dict)}
    except Exception:
        return {}


def published_signal_rows(published, now=None):
    """Rows for the non-BTC coins, from what the worker published: (compact rows
    for the main table, detail rows for the expander, notes about stale coins)."""
    now = now or datetime.now(timezone.utc)

    def pct(v):
        return f"{v:.1%}" if isinstance(v, (int, float)) else "—"

    def price(v):
        if not isinstance(v, (int, float)):
            return "—"
        return f"${v:,.4f}" if abs(v) < 10 else f"${v:,.2f}"

    compact, detail, notes = [], [], []
    for coin in ASSETS:
        if coin == "BTC" or coin not in published:
            continue
        info = published[coin]
        stamp = parse_time(info.get("t"))
        age = (now - stamp).total_seconds() if stamp else None
        if age is None or age > 120:
            how_long = ("a while" if age is None else "over an hour" if age > 3600
                        else f"{age / 60:.0f} min")
            notes.append(f"{coin}: no update for {how_long}")
        if not info.get("rows"):
            notes.append(f"{coin}: no open markets right now")
        for r in info.get("rows") or []:
            minutes = r.get("minutes_left")
            minutes = round(minutes, 1) if isinstance(minutes, (int, float)) else None
            compact.append({
                "Coin": coin,
                "Signal": r.get("signal", ""),
                "Side": r.get("best_side") or "—",
                "Edge": pct(r.get("edge")),
                "Min left": minutes,
                "Strike": price(r.get("strike")),
                "Model": pct(r.get("p_raw")),
                "Market": pct(r.get("mid")),
                "Blend": pct(r.get("p_yes")),
            })
            detail.append({
                "Coin": coin, "Market": r.get("ticker", ""), "Strike": price(r.get("strike")),
                "Min left": minutes, "YES model": pct(r.get("p_raw")),
                "Mkt mid": pct(r.get("mid")), "YES blended": pct(r.get("p_yes")),
                "YES ask": pct(r.get("yes_ask")), "NO ask": pct(r.get("no_ask")),
                "Best side": r.get("best_side") or "—", "Best edge": pct(r.get("edge")),
                "Signal": r.get("signal", ""), "Note": r.get("reason") or "—",
            })
    return compact, detail, notes


def render_edge_log():
    st.subheader("Threshold events")
    events = load_edge_events()
    if not events:
        st.info(
            "Nothing recorded yet. Each time the edge reaches your minimum, the worker "
            "adds a line here saying whether an order was placed or why not."
        )
        return
    show_df(edge_events_frame(events))
    placed = sum(1 for e in events if e.get("outcome") == "PLACED")
    st.caption(
        f"Last {min(len(events), 40)} of {len(events)} recorded events (newest first). "
        f"{placed} resulted in an order. Repeats of the same reason for the same market "
        "are collapsed to one line per minute (per 5 minutes for 'already holding')."
    )


@st.cache_data(ttl=120, show_spinner=False)
def load_market_results():
    """Outcomes the worker saved for EVERY market it watched ({ticker: "yes"/"no"}), plus a
    note if the table is missing. Instant, unlike asking Kalshi market by market."""
    if not supabase:
        return {}, "Supabase is not connected."
    try:
        rows = db_fetch_all(
            lambda: supabase.table("market_results").select("ticker,result"),
            max_rows=60000,
        )
        return {r["ticker"]: str(r.get("result", "")).lower() for r in rows
                if str(r.get("result", "")).lower() in ("yes", "no")}, None
    except Exception as exc:
        return {}, str(exc)[:200]


@st.cache_data(ttl=300, show_spinner=False)
def load_signal_history(coin="BTC"):
    """Newest ~20k logged signals for one coin (cached 5 min so the 5-second refresh
    doesn't re-download them)."""
    if not supabase:
        return []
    base = "ticker,minutes_left,yes_probability,yes_ask,no_ask,btc_price,strike,market_verified"
    pattern = f"KX{coin}15M-%"
    # the shadow model's columns exist only after the one-time SQL; try with them first
    mom = ",spot_chg_30s,spot_chg_60s,spot_chg_180s,btc_chg_60s"
    flow = ",book_imb,book_depth,flow_60s,flow_180s,trade_vol_180s"
    for cols in (base + ",shadow_prob,shadow_iv,realized_vol" + mom + flow,
                 base + ",shadow_prob,shadow_iv,realized_vol" + mom,
                 base + ",shadow_prob,shadow_iv,realized_vol", base + ",shadow_prob,shadow_iv", base):
        try:
            rows = db_fetch_all(
                lambda cols=cols: supabase.table("prediction_signals")
                .select(cols + ",recorded_at")
                .like("ticker", pattern)
                .order("recorded_at", desc=True),
                max_rows=20000 if coin in ("BTC", "ETH", "XRP", "SOL", "DOGE") else 8000,
            )
            for row in rows:  # downstream slicing code reads "created_at"
                row["created_at"] = row.get("recorded_at")
            return rows
        except Exception:
            continue
    try:  # last resort: no recorded_at column either
        return db_fetch_all(
            lambda: supabase.table("prediction_signals").select(base)
            .like("ticker", pattern)
        )
    except Exception:
        return []


def load_trades():
    if not supabase:
        return []
    try:
        rows = db_fetch_all(
            lambda: supabase.table("paper_trades")
            .select("*")
            .order("entered_at", desc=False),
            max_rows=20000,
        )
        trades = []
        for row in rows:
            for field in (
                "contracts", "entry_price", "estimated_fee", "total_cost",
                "model_probability", "estimated_edge", "strike", "pnl", "payout",
                "fill_count", "remaining_count",
            ):
                if row.get(field) is not None:
                    row[field] = float(row[field])
            row.setdefault("status", "OPEN")
            row.setdefault("pnl", 0.0)
            row.setdefault("mode", "PAPER")
            trades.append(row)
        return trades
    except Exception as exc:
        st.warning(f"Could not load trades from Supabase: {exc}")
        return []


# ---------------------------- Worker link (bot_state table) ------------------
def load_bot_state(key):
    if not supabase:
        return None
    try:
        rows = (
            supabase.table("bot_state").select("value").eq("key", key).limit(1)
            .execute().data or []
        )
        return rows[0]["value"] if rows else None
    except Exception:
        return None


def save_bot_state(key, value):
    if not supabase:
        return False
    try:
        supabase.table("bot_state").upsert(
            {"key": key, "value": value,
             "updated_at": datetime.now(timezone.utc).isoformat()},
            on_conflict="key",
        ).execute()
        return True
    except Exception as exc:
        st.warning(f"Could not save to bot_state (did you run the SQL in SETUP.md?): {exc}")
        return False


@st.cache_data(ttl=4, show_spinner=False)
def load_heartbeat():
    return load_bot_state("heartbeat")


@st.cache_data(ttl=15, show_spinner=False)
def load_saved_settings():
    return normalize_settings(load_bot_state("settings"))


@st.cache_data(ttl=8, show_spinner=False)
def load_trades_cached():
    return load_trades()


heartbeat = load_heartbeat() or {}
_hb_time = parse_time(heartbeat.get("beat_at"))
worker_age = (datetime.now(timezone.utc) - _hb_time).total_seconds() if _hb_time else None
worker_alive = worker_age is not None and worker_age < 60
SAVED = load_saved_settings()


# ---------------------------- Kalshi auth + live orders ---------------------
class AmbiguousOrder(Exception):
    """The order may or may not have reached Kalshi (timeout / 5xx)."""


def _load_private_key():
    private_pem = st.secrets.get("KALSHI_PRIVATE_KEY", "")
    if not private_pem:
        raise ValueError("KALSHI_PRIVATE_KEY missing from Streamlit Secrets.")
    return serialization.load_pem_private_key(
        str(private_pem).encode("utf-8"), password=None
    )


def kalshi_signed_headers(method: str, path: str) -> dict:
    key_id = str(st.secrets.get("KALSHI_API_KEY_ID", "")).strip()
    if not key_id:
        raise ValueError("KALSHI_API_KEY_ID missing from Streamlit Secrets.")

    private_key = _load_private_key()
    timestamp = str(int(time.time() * 1000))
    message = f"{timestamp}{method}{path}".encode("utf-8")

    if isinstance(private_key, ed25519.Ed25519PrivateKey):
        signature = private_key.sign(message)
    elif isinstance(private_key, rsa.RSAPrivateKey):
        signature = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
    else:
        raise ValueError("Unsupported private-key type.")

    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("utf-8"),
        "Content-Type": "application/json",
    }


@st.cache_resource
def _auth_memory():
    return {}


def kalshi_auth_status_resilient():
    """Same as kalshi_auth_status(), but if Kalshi rate-limits (HTTP 429) a
    refresh, keep showing the last good result instead of an error."""
    result = kalshi_auth_status()
    memory = _auth_memory()
    if result.get("ok"):
        memory["good"] = result
    elif "429" in str(result.get("message", "")) and "good" in memory:
        return {**memory["good"],
                "message": "Authenticated (balance from a moment ago; Kalshi rate-limited a refresh)."}
    return result


@st.cache_data(ttl=60, show_spinner=False)
def kalshi_auth_status():
    key_id = st.secrets.get("KALSHI_API_KEY_ID", "")
    private_pem = st.secrets.get("KALSHI_PRIVATE_KEY", "")
    if not key_id or not private_pem:
        return {
            "ok": False,
            "message": "API credentials not found in Streamlit Secrets.",
            "balance": None,
            "balance_raw": None,
        }

    try:
        path = "/trade-api/v2/portfolio/balance"
        headers = kalshi_signed_headers("GET", path)
        response = requests.get(f"{KALSHI}/portfolio/balance", headers=headers, timeout=12)

        if response.status_code == 200:
            balance_cents = response.json().get("balance")
            raw = float(balance_cents) / 100 if balance_cents is not None else None
            balance_str = f"${raw:,.2f}" if raw is not None else None
            return {
                "ok": True,
                "message": "Authenticated successfully.",
                "balance": balance_str,
                "balance_raw": raw,
            }
        if response.status_code == 401:
            msg = "Kalshi rejected credentials (HTTP 401)."
        elif response.status_code == 403:
            msg = "Kalshi denied access (HTTP 403). Check scopes/IP."
        else:
            msg = f"Kalshi returned HTTP {response.status_code}."
        return {"ok": False, "message": msg, "balance": None, "balance_raw": None}
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Auth check failed: {exc}",
            "balance": None,
            "balance_raw": None,
        }


def place_live_order(
    ticker: str,
    side_yes_no: str,
    contracts: int,
    entry_price: float,
    time_in_force: str = "immediate_or_cancel",
) -> dict:
    if side_yes_no.upper() == "YES":
        v2_side = "bid"
        yes_price = entry_price
    else:
        v2_side = "ask"
        yes_price = 1.0 - entry_price

    path = "/trade-api/v2/portfolio/events/orders"
    client_order_id = str(uuid.uuid4())
    body = {
        "ticker": ticker,
        "side": v2_side,
        "count": f"{float(contracts):.2f}",
        "price": f"{yes_price:.4f}",
        "time_in_force": time_in_force,
        "self_trade_prevention_type": "taker_at_cross",
        "client_order_id": client_order_id,
    }

    headers = kalshi_signed_headers("POST", path)
    try:
        resp = requests.post(
            f"https://external-api.kalshi.com{path}",
            headers=headers,
            json=body,
            timeout=15,
        )
    except requests.RequestException as exc:
        raise AmbiguousOrder(f"No response from Kalshi: {exc}") from exc

    if resp.status_code in (200, 201):
        data = resp.json()
        data["client_order_id"] = client_order_id
        return data

    try:
        err = resp.json()
    except Exception:
        err = {"raw": resp.text[:800]}
    if resp.status_code >= 500:
        raise AmbiguousOrder(f"Kalshi HTTP {resp.status_code}: {err}")
    raise RuntimeError(f"Kalshi order rejected HTTP {resp.status_code}: {err}")


def get_orderbook(ticker: str, depth: int = 10) -> dict:
    r = requests.get(
        f"{KALSHI}/markets/{ticker}/orderbook",
        params={"depth": depth},
        headers=HEADERS,
        timeout=8,
    )
    r.raise_for_status()
    return r.json().get("orderbook_fp", {}) or {}


@st.cache_data(ttl=3, show_spinner=False)
def get_orderbook_cached(ticker: str) -> dict:
    return get_orderbook(ticker, depth=10)


# ---------------------------- Data feeds ------------------------------------
def _fetch_price(name):
    try:
        if name == "coinbase":
            r = requests.get(
                f"{COINBASE}/products/BTC-USD/ticker", headers=HEADERS, timeout=6
            )
            r.raise_for_status()
            return name, float(r.json()["price"])
        if name == "kraken":
            r = requests.get(
                "https://api.kraken.com/0/public/Ticker",
                params={"pair": "XBTUSD"},
                headers=HEADERS,
                timeout=6,
            )
            r.raise_for_status()
            first = next(iter(r.json()["result"].values()))
            return name, float(first["c"][0])
        if name == "bitstamp":
            r = requests.get(
                "https://www.bitstamp.net/api/v2/ticker/btcusd/",
                headers=HEADERS,
                timeout=6,
            )
            r.raise_for_status()
            return name, float(r.json()["last"])
        if name == "gemini":
            r = requests.get(
                "https://api.gemini.com/v1/pubticker/btcusd",
                headers=HEADERS,
                timeout=6,
            )
            r.raise_for_status()
            return name, float(r.json()["last"])
    except Exception:
        pass
    return name, None


@st.cache_resource
def _last_good_market_data():
    """One small dict that survives Streamlit's script re-runs (module globals do not)."""
    return {"data": None, "at": 0.0}


MARKET_DATA_STALE_SECONDS = 600     # keep showing the last good price this long if feeds fail


def get_market_data():
    """Live price data, but a short outage of Coinbase (or the others) must not blank the
    whole dashboard: try twice, then fall back to the last good reading for up to 10 minutes."""
    last_exc = None
    keep = _last_good_market_data()
    for attempt in range(2):
        try:
            data = _fetch_market_data()
            keep.update(data=data, at=time.time())
            return data
        except Exception as exc:          # noqa: BLE001 (any feed failure)
            last_exc = exc
            time.sleep(0.6)
    age = time.time() - keep["at"]
    if keep["data"] is not None and age <= MARKET_DATA_STALE_SECONDS:
        st.session_state["price_feed_note"] = (
            f"Price feed hiccup ({last_exc}). Showing the last good prices from {int(age)}s ago; "
            "the worker is unaffected.")
        return keep["data"]
    raise last_exc


@st.cache_data(ttl=4, show_spinner=False)
def _fetch_market_data():
    """Composite spot (median of venues, a closer proxy to BRTI than Coinbase
    alone) plus Coinbase 1-minute candles for volatility."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        venues = dict(
            pool.map(_fetch_price, ["coinbase", "kraken", "bitstamp", "gemini"])
        )
    venues = {k: v for k, v in venues.items() if v and v > 0}
    if not venues:
        raise ValueError("No exchange price available (Coinbase, Kraken, Bitstamp, Gemini all failed).")
    median = statistics.median(venues.values())
    venues = {k: v for k, v in venues.items() if abs(v / median - 1.0) < 0.005}
    spot = statistics.median(venues.values())

    closes = None
    try:
        candles = requests.get(
            f"{COINBASE}/products/BTC-USD/candles",
            params={"granularity": 60},
            headers=HEADERS,
            timeout=10,
        )
        candles.raise_for_status()
        rows = sorted(candles.json(), key=lambda x: x[0])
        closes = [float(x[4]) for x in rows if float(x[4]) > 0]
    except Exception:
        closes = None
    if not closes or len(closes) < 62:
        # Coinbase blocked or down (it sometimes refuses cloud servers): use Kraken's 1-minute candles.
        kr = requests.get(
            "https://api.kraken.com/0/public/OHLC",
            params={"pair": "XBTUSD", "interval": 1},
            headers=HEADERS,
            timeout=10,
        )
        kr.raise_for_status()
        result = kr.json()["result"]
        krows = next(v for k, v in result.items() if k != "last")
        closes = [float(x[4]) for x in krows if float(x[4]) > 0]
    closes = closes[:-1]  # drop the in-progress candle
    if len(closes) < 61:
        raise ValueError("Coinbase returned too few one-minute candles.")
    returns = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    return spot, venues, closes, returns


@st.cache_data(ttl=4, show_spinner=False)
def get_kalshi_markets():
    response = requests.get(
        f"{KALSHI}/markets",
        params={"series_ticker": "KXBTC15M", "status": "open", "limit": 200},
        headers=HEADERS,
        timeout=12,
    )
    response.raise_for_status()
    return response.json().get("markets", [])


def get_kalshi_market(ticker):
    url = f"{KALSHI}/markets/{ticker}"
    response = requests.get(url, headers=HEADERS, timeout=10)
    if response.status_code == 404:
        response = requests.get(
            f"{KALSHI}/historical/markets/{ticker}",
            headers=HEADERS,
            timeout=10,
        )
    response.raise_for_status()
    return response.json().get("market", {})


# ---------------------------- Helpers ---------------------------------------


def local_dt(value):
    """A UTC timestamp as a real datetime in Chicago wall-clock time (NaT if unknown).
    Unlike to_local() this is not text, so table columns sort by the actual time."""
    parsed = value if isinstance(value, datetime) else parse_time(value)
    if parsed is None:
        return pd.NaT
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return pd.Timestamp(parsed.astimezone(LOCAL_TZ).replace(tzinfo=None))


def to_local(value, fmt="%Y-%m-%d %I:%M:%S %p"):
    """Format a UTC timestamp (ISO string or datetime) in Chicago time."""
    parsed = value if isinstance(value, datetime) else parse_time(value)
    if parsed is None:
        return "—"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(LOCAL_TZ).strftime(fmt)


def trades_frame(trades):
    """DataFrame for display, with timestamps shown in Chicago time."""
    frame = pd.DataFrame(trades)
    for col in ("entered_at", "settled_at", "last_settlement_check"):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col].apply(local_dt))
    return frame


def trades_by_mode(trades, mode):
    mode = mode.upper()
    return [t for t in trades if trade_mode(t) == mode]


def realized_pnl(trades):
    return sum(
        float(t.get("pnl", 0.0) or 0.0)
        for t in trades
        if t.get("status") in ("WON", "LOST")
    )


def open_positions_list(trades):
    return [t for t in trades if t.get("status") == "OPEN"]


def settled_list(trades):
    return [t for t in trades if t.get("status") in ("WON", "LOST")]


def add_event(trade, event, settlement="—"):
    if event == "OPENED":
        timestamp = trade["entered_at"]
    else:
        timestamp = trade.get("settled_at") or datetime.now(timezone.utc).isoformat()
    st.session_state.trade_events.append(
        {
            "Time (UTC)": timestamp,
            "Event": event,
            "Mode": trade.get("mode", "PAPER"),
            "Trade ID": trade.get("trade_id", ""),
            "Market": trade.get("ticker", ""),
            "Side": trade.get("side", ""),
            "Contracts": trade.get("contracts", 0),
            "Price": trade.get("entry_price"),
            "Settlement": settlement,
            "Fees ($)": trade.get("estimated_fee", 0.0),
            "Win prob": trade.get("model_probability"),
            "Edge": trade.get("estimated_edge"),
            "Realized P/L ($)": trade.get("pnl", 0.0),
            "Status": trade.get("status", ""),
            "Kalshi Order ID": trade.get("kalshi_order_id", ""),
        }
    )


def merged_trade_log(events):
    """One row per trade (not one row for opening and another for closing).
    Open trades show OPEN with no P/L yet; settled ones show both times and the result."""
    ev = pd.DataFrame(events)
    rows = []
    for _tid, grp in ev.groupby("Trade ID", sort=False):
        opened = grp[grp["Event"] == "OPENED"]
        closed = grp[grp["Event"] == "CLOSED"]
        base = opened.iloc[0] if len(opened) else closed.iloc[0]
        status = str(base.get("Status") or "")
        done = status in ("WON", "LOST")
        rows.append({
            "_sort": str(opened.iloc[0]["Time (UTC)"] if len(opened) else closed.iloc[-1]["Time (UTC)"]),
            "Opened (Chicago)": local_dt(opened.iloc[0]["Time (UTC)"]) if len(opened) else pd.NaT,
            "Closed (Chicago)": local_dt(closed.iloc[-1]["Time (UTC)"]) if len(closed) else pd.NaT,
            "Coin": coin_of(base.get("Market")) or "?",
            "Mode": base.get("Mode"), "Trade ID": base.get("Trade ID"), "Market": base.get("Market"),
            "Side": base.get("Side"), "Contracts": base.get("Contracts"), "Price": base.get("Price"),
            "Fees ($)": base.get("Fees ($)"),
            "Win prob": pd.to_numeric(base.get("Win prob"), errors="coerce"),
            "Edge": pd.to_numeric(base.get("Edge"), errors="coerce"),
            "Realized P/L ($)": base.get("Realized P/L ($)") if done else None,
            "Status": status if status else "OPEN",
            "Kalshi Order ID": base.get("Kalshi Order ID"),
        })
    out = pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")
    for col in ("Opened (Chicago)", "Closed (Chicago)"):
        out[col] = pd.to_datetime(out[col])
    return out.reset_index(drop=True)


def todays_realized_pnl(trades, day=None, mode=None):
    """Realized P/L for a Chicago calendar day. Optionally filter to PAPER or LIVE only."""
    if day is None:
        day = datetime.now(timezone.utc).astimezone(LOCAL_TZ).date()
    total = 0.0
    for t in trades:
        if mode is not None and trade_mode(t) != mode.upper():
            continue
        if t.get("status") not in ("WON", "LOST"):
            continue
        settled_dt = parse_time(t.get("settled_at"))
        if settled_dt and settled_dt.astimezone(LOCAL_TZ).date() == day:
            total += float(t.get("pnl", 0.0) or 0.0)
    return total


def settle_open_trades():
    now = datetime.now(timezone.utc)
    for trade in st.session_state.paper_trades:
        if trade.get("status") != "OPEN":
            continue
        last_check = parse_time(trade.get("last_settlement_check"))
        if last_check and (now - last_check).total_seconds() < SETTLE_CHECK_SECONDS:
            continue
        try:
            market = get_kalshi_market(trade["ticker"])
        except Exception:
            continue

        status = str(market.get("status", "")).lower()
        result = str(market.get("result", "")).lower()
        trade["last_settlement_check"] = now.isoformat()
        trade["exchange_status"] = status or "unknown"

        if status == "finalized" and result in ("yes", "no"):
            payout = (
                float(trade["contracts"])
                if result == str(trade["side"]).lower()
                else 0.0
            )
            trade["payout"] = payout
            trade["pnl"] = payout - float(trade["total_cost"])
            trade["status"] = "WON" if trade["pnl"] > 0 else "LOST"
            trade["settled_at"] = datetime.now(timezone.utc).isoformat()
            st.session_state.outcomes[trade["ticker"]] = result
            add_event(trade, "CLOSED", result.upper())
            db_update_trade(trade)


# ---------------------------- Order entry -----------------------------------
def attempt_entry(
    *, ticker, title, strike, side, prob, quote_ask, mode, tif,
    risk_budget, available, max_contracts, min_edge, slippage, now, min_prob=0.0,
    max_price=0.99,
):
    """Check the real orderbook, then (1) reserve the trade row, (2) send the
    order if live, (3) reconcile with the actual fill. Returns a trade dict,
    or None if nothing was entered."""
    live = mode == "LIVE"

    if prob < min_prob:
        return None, f"win probability {prob:.0%} is below your minimum {min_prob:.0%}"

    quantity, _, _ = size_contracts(quote_ask, risk_budget, available, max_contracts)
    if quantity <= 0:
        return None, (
            f"risk budget ${risk_budget:.2f} too small for a ${quote_ask:.2f} contract"
        )

    try:
        book = get_orderbook(ticker, depth=10)
        book_ask, book_size = best_ask_and_size(book, side)
    except Exception as exc:
        return None, f"orderbook fetch failed: {str(exc)[:80]}"

    if book_ask is None or book_size < 1:
        keys = ",".join(sorted(book.keys())) if isinstance(book, dict) else "?"
        return None, f"no ask depth in book (book keys: {keys or 'none'})"

    exec_price = min(book_ask + slippage, 0.99)
    if exec_price > max_price + 1e-9:
        return None, f"price ${exec_price:.2f} is above your ${max_price:.2f} highest-price cap"
    edge_after = prob - exec_price - fee_per_contract(exec_price)
    if edge_after < min_edge:
        return None, (
            f"edge fell to {edge_after:.1%} at book ask ${book_ask:.2f}"
            f" + {slippage * 100:.0f}¢ slippage (needs {min_edge:.0%})"
        )

    cap = int(book_size)
    if max_contracts is not None:
        cap = min(cap, int(max_contracts))
    quantity, fee, total_cost = size_contracts(exec_price, risk_budget, available, cap)
    if quantity < 1:
        return None, f"can't afford 1 contract at ${exec_price:.2f} within risk budget"

    trade = {
        "trade_id": uuid.uuid4().hex[:10].upper(),
        "entered_at": now.isoformat(),
        "ticker": ticker,
        "question": title + (LATE_TAG if min_edge is not None and min_edge <= -0.99 else ""),
        "side": side,
        "contracts": quantity,
        "entry_price": exec_price,
        "estimated_fee": fee,
        "total_cost": total_cost,
        "model_probability": prob,
        "estimated_edge": edge_after,
        "strike": strike,
        "status": "OPEN",
        "exchange_status": "waiting for final settlement",
        "last_settlement_check": None,
        "pnl": 0.0,
        "mode": mode,
        "kalshi_order_id": None,
        "client_order_id": None,
        "fill_count": None,
        "remaining_count": None,
    }

    # Reserve the row first. A unique index on open (ticker, side, mode) makes
    # a second tab/session fail here, before any real order is sent.
    if not db_insert_trade(trade):
        if not supabase:
            return None, "Supabase not connected"
        return None, "database refused the trade (duplicate or save error, see warning)"

    if not live:
        return trade, "entered"

    try:
        order_resp = place_live_order(
            ticker=ticker,
            side_yes_no=side,
            contracts=quantity,
            entry_price=exec_price,
            time_in_force=tif,
        )
    except AmbiguousOrder as exc:
        trade["status"] = "REVIEW"
        trade["exchange_status"] = "ORDER STATE UNKNOWN - check Kalshi"
        db_update_trade(trade)
        st.error(
            f"Order state unknown for {ticker} {side}: {exc}. "
            "Check Kalshi manually; the trade is flagged REVIEW."
        )
        return trade, "order state unknown (REVIEW)"
    except Exception as exc:
        db_delete_trade(trade["trade_id"])
        st.error(f"Live order failed for {ticker}: {exc}")
        return None, f"order rejected: {str(exc)[:80]}"

    fill_count = float(order_resp.get("fill_count", 0) or 0)
    remaining = float(order_resp.get("remaining_count", 0) or 0)
    trade["kalshi_order_id"] = order_resp.get("order_id")
    trade["client_order_id"] = order_resp.get("client_order_id")
    trade["fill_count"] = fill_count
    trade["remaining_count"] = remaining

    if fill_count <= 0:
        db_delete_trade(trade["trade_id"])
        st.toast(f"Unfilled IOC: {ticker} {side}", icon="⚠️")
        return None, "IOC order unfilled"

    if fill_count < quantity:
        trade["contracts"] = int(fill_count)
        trade["estimated_fee"] = fee_for_order(exec_price, int(fill_count))
        trade["total_cost"] = exec_price * int(fill_count) + trade["estimated_fee"]
    db_update_trade(trade)

    st.toast(
        f"LIVE FILL: {int(fill_count)} {side} of {ticker} @ ${exec_price:.2f}",
        icon="💰",
    )
    return trade, "entered"


# ---------------------------- Calibration -----------------------------------
def _ensure_outcomes(tickers, open_tickers):
    """Fetch settlement results for a few unresolved markets per refresh and
    cache them in session state. Returns how many are still pending."""
    outcomes = st.session_state.outcomes
    stored, _err = load_market_results()
    for t, r in stored.items():
        outcomes.setdefault(t, r)
    attempts = st.session_state.calib_attempts
    pending = list(dict.fromkeys(
        t for t in tickers
        if t not in outcomes and t not in open_tickers and attempts.get(t, 0) < 4
    ))
    for ticker in pending[:CALIB_FETCH_PER_RUN]:
        try:
            market = get_kalshi_market(ticker)
        except Exception:
            attempts[ticker] = attempts.get(ticker, 0) + 1
            continue
        result = str(market.get("result", "")).lower()
        if str(market.get("status", "")).lower() == "finalized" and result in ("yes", "no"):
            outcomes[ticker] = result
        else:
            attempts[ticker] = attempts.get(ticker, 0) + 1
    return max(0, len(pending) - CALIB_FETCH_PER_RUN)


def _money(v):
    return f"-${abs(v):,.2f}" if v < 0 else f"+${v:,.2f}"


REPORT_MIN_TRADES = 30   # below this the verdict says "too few to judge"
REPORT_GAP = 0.05        # model vs reality gap (5 points) that counts as a real difference


def trade_report(trades):
    """Plain-language scorecard from settled trades. For every trade we know the
    probability the model gave the side we bought, the price we paid, and
    whether it won. No Kalshi lookups needed."""
    settled = [
        t for t in trades
        if t.get("status") in ("WON", "LOST") and t.get("model_probability") is not None
        and t.get("entry_price") is not None
    ]
    if not settled:
        return None
    df = pd.DataFrame(settled)
    df["won"] = (df["status"] == "WON").astype(float)
    df["model_probability"] = pd.to_numeric(df["model_probability"], errors="coerce")
    df["entry_price"] = pd.to_numeric(df["entry_price"], errors="coerce")
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["model_probability", "entry_price"])
    if df.empty:
        return None
    # What the model expected to make on each trade: its win chance times the
    # $1 payout per contract, minus what the trade cost (fees included).
    contracts = pd.to_numeric(df.get("contracts"), errors="coerce")
    cost = pd.to_numeric(df.get("total_cost"), errors="coerce")
    df["exp_pnl"] = (df["model_probability"] * contracts - cost).fillna(0.0)
    # running totals in the order trades settled (entry time if no settle time was saved)
    def _when(name):
        if name in df.columns:
            return pd.to_datetime(df[name], utc=True, errors="coerce")
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    df["when"] = _when("settled_at").fillna(_when("entered_at"))
    timed = df.dropna(subset=["when"]).sort_values("when")
    curve = None
    if not timed.empty:
        curve = pd.DataFrame({
            "time": timed["when"].dt.tz_convert(LOCAL_TZ),
            "Actual": timed["pnl"].cumsum().to_numpy(),
            "Predicted": timed["exp_pnl"].cumsum().to_numpy(),
        })
        start = pd.DataFrame({"time": [curve["time"].iloc[0] - pd.Timedelta(minutes=1)],
                              "Actual": [0.0], "Predicted": [0.0]})
        curve = pd.concat([start, curve], ignore_index=True)  # lines start from zero
    n = len(df)
    said, actual, price = (float(df["model_probability"].mean()),
                           float(df["won"].mean()), float(df["entry_price"].mean()))
    if n < REPORT_MIN_TRADES:
        verdict = (f"Too early to judge: only {n} settled trades. Wait for at least "
                   f"{REPORT_MIN_TRADES}, ideally a few hundred.")
        level = "info"
    elif actual < said - REPORT_GAP:
        verdict = ("The model is overconfident: it promised more wins than it delivered. "
                   "Trust it less (lower the Model weight) or trade less.")
        level = "warning"
    elif actual > said + REPORT_GAP:
        verdict = "The model is underconfident: it won more often than it predicted."
        level = "success"
    else:
        verdict = "The model's win rate is close to what it predicted."
        level = "success"
    buckets = pd.cut(df["entry_price"], [0, 0.15, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0],
                     labels=["under 15¢", "15-30¢", "30-50¢", "50-60¢", "60-70¢",
                             "70-80¢", "80-90¢", "90-100¢"])
    table = (
        df.assign(bucket=buckets).groupby("bucket", observed=True)
        .agg(Trades=("won", "size"), said=("model_probability", "mean"),
             won=("won", "mean"), Profit=("pnl", "sum"), Expected=("exp_pnl", "sum"))
        .reset_index()
    )
    table = pd.DataFrame({
        "Price paid": table["bucket"].astype(str),
        "Trades": table["Trades"],
        "Model said you'd win": table["said"].map(lambda v: f"{v:.0%}"),
        "You actually won": table["won"].map(lambda v: f"{v:.0%}"),
        "Predicted profit": table["Expected"].map(_money),
        "Actual profit": table["Profit"].map(_money),
    })
    return {"n": n, "said": said, "actual": actual, "price": price,
            "profit": float(df["pnl"].sum()), "expected": float(df["exp_pnl"].sum()),
            "verdict": verdict, "level": level, "table": table, "curve": curve}


def profit_over_time_chart(curve, window=None):
    """Running profit as trades settled: what you actually made vs what the model predicted.
    `window` = (start, end) as naive Chicago datetimes: the chart then covers exactly that time
    range (so a single trade shows up where it happened), with the lines running flat to the end."""
    curve = curve.copy()
    curve["time"] = pd.to_datetime(curve["time"]).dt.tz_localize(None) \
        if getattr(curve["time"].dt, "tz", None) is not None else pd.to_datetime(curve["time"])
    domain = None
    if window is not None:
        w_start, w_end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        last = curve.iloc[-1]
        curve = pd.concat([
            pd.DataFrame({"time": [w_start], "Actual": [0.0], "Predicted": [0.0]}),
            curve,
            pd.DataFrame({"time": [w_end], "Actual": [last["Actual"]], "Predicted": [last["Predicted"]]}),
        ], ignore_index=True)
        domain = [w_start.isoformat(), w_end.isoformat()]
    elif (curve["time"].iloc[-1] - curve["time"].iloc[0]) < pd.Timedelta(minutes=10):
        # a handful of trades minutes apart: give the axis room so labels are minutes, not seconds
        domain = [(curve["time"].iloc[-1] - pd.Timedelta(minutes=15)).isoformat(),
                  (curve["time"].iloc[-1] + pd.Timedelta(minutes=5)).isoformat()]
    long = curve.melt("time", ["Predicted", "Actual"], var_name="Line", value_name="dollars")
    long["label"] = long["dollars"].map(_money)
    order = ["Predicted", "Actual"]
    x_scale = alt.Scale(domain=domain) if domain else alt.Scale()
    base = alt.Chart(long).encode(
        x=alt.X("time:T", title="Chicago time", scale=x_scale, axis=alt.Axis(format="%-I:%M %p")),
        y=alt.Y("dollars:Q", title="Running profit / loss ($)"),
        color=alt.Color("Line:N", sort=order, scale=alt.Scale(
            domain=order, range=["#8e9bb0", "#3b9ae1"]), legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("Line:N", scale=alt.Scale(
            domain=order, range=[[6, 4], [1, 0]]), legend=None),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%b %-d, %-I:%M:%S %p"),
                 alt.Tooltip("Line:N", title=""),
                 alt.Tooltip("label:N", title="Running total")],
    )
    lines = base.mark_line(interpolate="step-after", strokeWidth=2.5,
                           point=alt.OverlayMarkDef(size=16))
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#888").encode(y="y:Q")
    return (lines + zero).properties(height=280)


def coin_breakdown(trades):
    """One row per coin that has settled trades."""
    rows = []
    for coin in ASSETS:
        report = trade_report([t for t in trades if coin_of(t.get("ticker")) in
                               ((coin, None) if coin == "BTC" else (coin,))])
        if report:
            rows.append({
                "Coin": coin, "Trades": report["n"],
                "Model said you'd win": f"{report['said']:.0%}",
                "You actually won": f"{report['actual']:.0%}",
                "Predicted profit": _money(report["expected"]),
                "Actual profit": _money(report["profit"]),
            })
    return pd.DataFrame(rows)


REPORT_RANGES = ["Last hour", "Last 3 hours", "Last 6 hours", "Last 24 hours", "Last 3 days",
                 "Last 7 days", "Today", "All time"]
REPORT_RULES = ["All trades", "Late rule only", "Everything except the late rule"]


def is_late_trade(trade):
    return LATE_TAG.strip() in str(trade.get("question") or "")


def report_window_start(time_range, now):
    """UTC start of a report time range (None for All time)."""
    if time_range == "Today":
        local_now = now.astimezone(LOCAL_TZ)
        return local_now.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    hours = {"Last hour": 1, "Last 3 hours": 3, "Last 6 hours": 6, "Last 24 hours": 24,
             "Last 3 days": 72, "Last 7 days": 168}.get(time_range)
    return now - timedelta(hours=hours) if hours else None


def filter_report_trades(trades, time_range="All time", coins=None, rule="All trades", now=None):
    """Settled trades narrowed by when they settled, which coin, and whether the late rule made them."""
    now = now or datetime.now(timezone.utc)
    start = report_window_start(time_range, now)
    out = []
    for t in trades:
        if coins is not None and (coin_of(t.get("ticker")) or "BTC") not in coins:
            continue
        if rule == REPORT_RULES[1] and not is_late_trade(t):
            continue
        if rule == REPORT_RULES[2] and is_late_trade(t):
            continue
        if start is not None:
            when = parse_time(t.get("settled_at")) or parse_time(t.get("entered_at"))
            if when is None or when < start:
                continue
        out.append(t)
    return out


def render_report_card(live_trades, paper_trades):
    """Live and paper, each covering every coin, with a by-coin breakdown."""
    st.caption(
        "Built from your settled trades, with no extra lookups. It answers one question: "
        "when the model said a trade would win X% of the time, did it?"
    )
    options = ["Live trades", "Paper trades"]
    default = 0 if trade_report(live_trades) else 1
    choice = st.radio("Which trades", options, index=default, horizontal=True,
                      key="report_which", label_visibility="collapsed")
    trades = live_trades if choice == options[0] else paper_trades
    coin_choices = [c for c in ASSETS if any((coin_of(t.get("ticker")) or "BTC") == c for t in trades)]
    f1, f2, f3 = st.columns([2, 3, 3])
    time_range = f1.selectbox("Time range", REPORT_RANGES, index=len(REPORT_RANGES) - 1, key="report_range")
    picked = f2.multiselect("Coins", coin_choices, default=coin_choices, key="report_coins")
    rule = f3.radio("Which rule placed the trade", REPORT_RULES, key="report_rule")
    narrowed = (time_range != REPORT_RANGES[-1] or set(picked) != set(coin_choices)
                or rule != REPORT_RULES[0])
    trades = filter_report_trades(trades, time_range, picked, rule)
    if rule != REPORT_RULES[0]:
        tagged = [parse_time(t.get("entered_at")) for t in (live_trades if choice == options[0] else paper_trades)
                  if is_late_trade(t)]
        tagged = [x for x in tagged if x]
        if tagged:
            st.caption(f"Late-rule trades are tagged from {min(tagged).astimezone(LOCAL_TZ):%b %d} on. "
                       "Older trades were not tagged, so they count under 'except the late rule'.")
        else:
            st.caption("No late-rule trades are tagged yet. Tagging starts after the VM update, and "
                       "older trades can't be identified, so they count under 'except the late rule'.")
    report = trade_report(trades)
    if not report:
        st.info("No settled trades match these filters." if narrowed
                else "No settled trades in this group yet.")
        return
    c = st.columns(4)
    c[0].metric("Settled trades", report["n"])
    c[1].metric("Model said you'd win", f"{report['said']:.0%}")
    c[2].metric("You actually won", f"{report['actual']:.0%}")
    c[3].metric("Total profit", _money(report["profit"]))
    gap = report["profit"] - report["expected"]
    st.markdown(
        f"**Profit: predicted vs actual.** The model expected "
        f"**{money_md(report['expected'])}** on these trades. You actually made "
        f"**{money_md(report['profit'])}** ({money_md(gap)} vs the prediction)."
    )
    if report.get("curve") is not None:
        _now = datetime.now(timezone.utc)
        _start = report_window_start(time_range, _now)
        _window = ((local_dt(_start), local_dt(_now)) if _start is not None else None)
        show_chart(profit_over_time_chart(report["curve"], _window))
        st.caption("Each step is a trade settling. The dashed grey line is what the model "
                   "expected to have made by then; the blue line is what you actually made.")
    getattr(st, report["level"])(report["verdict"])
    by_coin = coin_breakdown(trades)
    if len(by_coin) > 1:
        st.markdown("**By coin**")
        show_df_logos(by_coin)
        st.markdown("**By price paid (all coins together)**")
    show_df(report["table"])
    st.caption(
        "Read the table like this: in each row, 'Model said' should be close to "
        "'You actually won'. If 'said' is much higher, the model is bragging in that "
        "price range. Small row counts are noisy; judge the overall verdict first."
    )


@st.cache_data(ttl=20, show_spinner=False)
def load_settings_log():
    state = load_bot_state("settings_log")
    return list((state or {}).get("entries") or [])


def render_settings_log():
    """Every settings change made with the Save button: when, which setting, from, to."""
    entries = load_settings_log()
    if not entries:
        st.info("No changes logged yet. From now on, every time you click Save and a setting is "
                "different, it is recorded here with the time, the old value and the new value. "
                "Changes made before this log existed were not recorded.")
        return
    rows = []
    for entry in entries:
        for change in entry.get("changes") or []:
            rows.append({
                "When (Chicago)": local_dt(entry.get("at")),
                "Setting": change.get("setting"),
                "From": change.get("from"),
                "To": change.get("to"),
            })
    frame = pd.DataFrame(rows)
    frame["When (Chicago)"] = pd.to_datetime(frame["When (Chicago)"])
    frame = frame.sort_values("When (Chicago)", ascending=False, kind="stable").reset_index(drop=True)
    names = sorted({r["Setting"] for r in rows})
    picked = st.multiselect("Show only these settings", names, key="settings_log_filter",
                            help="Leave empty to show every change.")
    if picked:
        frame = frame[frame["Setting"].isin(picked)].reset_index(drop=True)
    show_df(frame)
    st.caption("Logged when you click Save. Use it next to the report card: change one thing, "
               "note the time here, and compare the results before and after.")


def render_calibration_learning():
    """What the self-calibration loop learned, and every time it changed its mind."""
    saved = load_bot_state("calibration")
    if not isinstance(saved, dict) or not saved.get("buckets"):
        st.info("Nothing learned yet. The worker builds this table every 10 minutes from your "
                "settled trades, so it appears after the next VM update and a few minutes.")
        return
    on = bool(SAVED.get("autocal_enabled", False))
    stamp = parse_time(saved.get("updated_at"))
    when = stamp.astimezone(LOCAL_TZ).strftime("%b %d %I:%M %p") if stamp else "?"
    if on:
        st.success(f"ON: the bot is correcting its win probability using this table "
                   f"(learned from {saved.get('n', 0)} settled trades, updated {when} Chicago time).")
    else:
        st.warning(f"OFF: the table is only being learned, nothing is changed yet "
                   f"({saved.get('n', 0)} settled trades, updated {when} Chicago time). "
                   "Tick 'Let the bot correct its own overconfidence' in the sidebar and Save to use it.")
    rows = []
    for b in saved["buckets"]:
        if not b.get("n"):
            continue
        raw_pts = round(b["delta"] * 100)
        pts = min(0, raw_pts)   # the bot only ever lowers a probability
        if not b.get("applied"):
            note = f"waiting for more trades ({b['n']} of 10)"
        elif pts == 0:
            note = ("no change (it won more than expected, but the bot never raises a probability)"
                    if raw_pts > 0 else "no change needed")
        else:
            note = f"takes off {abs(pts)} point{'s' if abs(pts) != 1 else ''}"
        rows.append({
            "When the bot said": b["label"], "Trades": b["n"],
            "It said (avg)": f"{b['said']:.0%}", "It actually won": f"{b['won']:.0%}",
            "What the bot does": note,
        })
    show_df(pd.DataFrame(rows))
    st.caption("Small samples are shrunk toward 'the bot is right', so a handful of trades "
               "can't swing it. The edge uses the corrected number; your trade history keeps "
               "the original number, so the bot never learns from its own corrections.")
    st.markdown("**What changed**")
    log_rows = list(saved.get("log") or [])[::-1][:12]
    if not log_rows:
        st.caption("No changes yet.")
    for entry in log_rows:
        at = parse_time(entry.get("at"))
        label = at.astimezone(LOCAL_TZ).strftime("%b %d %I:%M %p") if at else "?"
        st.markdown(f"- **{label}**: {entry.get('text', '')}")


def run_sliced_calibration(open_tickers, coin="BTC"):
    """Where (if anywhere) does the raw model beat the market midpoint?
    Scores EVERY logged signal, then clusters by market so one market's many
    correlated rows count once. gain = market squared error - model squared
    error, so positive means the model was closer to the truth."""
    df = pd.DataFrame(load_signal_history(coin))
    if df.empty:
        return {"n": 0, "remaining": 0}
    for col in ("minutes_left", "yes_probability", "yes_ask", "no_ask", "btc_price", "strike"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["market_verified"] = df["market_verified"].fillna(False).astype(bool)
    df = df[
        df["market_verified"]
        & df[["minutes_left", "yes_probability", "yes_ask", "no_ask", "btc_price", "strike"]]
        .notna().all(axis=1)
    ].copy()
    if df.empty:
        return {"n": 0, "remaining": 0}

    remaining = _ensure_outcomes(df["ticker"].unique().tolist(), open_tickers)
    outcomes = st.session_state.outcomes
    df = df[df["ticker"].isin(outcomes.keys())].copy()
    if df.empty:
        return {"n": 0, "remaining": remaining}

    df["y"] = df["ticker"].map(lambda t: 1.0 if outcomes[t] == "yes" else 0.0)
    df["mid"] = (df["yes_ask"] + 1.0 - df["no_ask"]) / 2.0
    df["se_model"] = (df["yes_probability"] - df["y"]) ** 2
    df["se_mkt"] = (df["mid"] - df["y"]) ** 2
    df["gain"] = df["se_mkt"] - df["se_model"]
    df["dist_bps"] = np.log(df["btc_price"] / df["strike"]).abs() * 1e4

    # the market's price for the side it favours (50-100c): where is the model better?
    df["lead_price"] = np.maximum(df["mid"], 1.0 - df["mid"])
    slices = {
        "Price of the favoured side": pd.cut(
            df["lead_price"], [0.4999, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0],
            labels=["50-60c", "60-70c", "70-80c", "80-90c", "90-95c", "95-100c"],
        ),
        "Minutes left": pd.cut(
            df["minutes_left"], [0, 2, 4, 7, 11, 16],
            labels=["0-2", "2-4", "4-7", "7-11", "11-15"],
        ),
        "Distance from strike (bps)": pd.cut(
            df["dist_bps"], [-0.01, 2, 5, 10, 20, 50, 1e9],
            labels=["<2", "2-5", "5-10", "10-20", "20-50", "50+"],
        ),
    }
    if "created_at" in df.columns:
        hours = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ).dt.hour
        slices["Hour (Chicago)"] = pd.cut(
            hours, [-1, 3, 7, 11, 15, 19, 23],
            labels=["0-3", "4-7", "8-11", "12-15", "16-19", "20-23"],
        )

    rows = []
    for name, bucket in slices.items():
        tmp = df.assign(bucket=bucket).dropna(subset=["bucket"])
        per_market = (
            tmp.groupby(["bucket", "ticker"], observed=True)
            .agg(gain=("gain", "mean"), se_model=("se_model", "mean"), se_mkt=("se_mkt", "mean"))
            .reset_index()
        )
        for label, grp in per_market.groupby("bucket", observed=True):
            n = len(grp)
            if n < 5:
                continue
            sd = grp["gain"].std(ddof=1)
            t_stat = grp["gain"].mean() / (sd / math.sqrt(n)) if n >= 10 and sd and sd > 0 else None
            rows.append({
                "Slice": name,
                "Bucket": str(label),
                "Markets": n,
                "Brier model": round(float(grp["se_model"].mean()), 4),
                "Brier market": round(float(grp["se_mkt"].mean()), 4),
                "Gain (mkt − model)": round(float(grp["gain"].mean()), 4),
                "t-stat": round(float(t_stat), 2) if t_stat is not None else None,
            })
    return {
        "n": int(df["ticker"].nunique()),
        "remaining": remaining,
        "table": pd.DataFrame(rows),
    }


def run_calibration(checkpoint, open_tickers, model_weight, coin="BTC"):
    """Does the raw model (or the blended probability) beat the market's own
    midpoint? Samples one logged signal per market near `checkpoint` minutes
    left and scores it against the settled outcome (Brier score)."""
    if not supabase:
        return None
    df = pd.DataFrame(load_signal_history(coin))
    if df.empty:
        return {"n": 0, "remaining": 0}

    for col in ("minutes_left", "yes_probability", "yes_ask", "no_ask", "shadow_prob", "shadow_iv",
                "realized_vol", "btc_price", "strike"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["market_verified"] = df["market_verified"].fillna(False).astype(bool)
    df = df[
        df["market_verified"]
        & df[["minutes_left", "yes_probability", "yes_ask", "no_ask"]].notna().all(axis=1)
    ].copy()
    df["dist"] = (df["minutes_left"] - checkpoint).abs()
    df = df[df["dist"] <= 1.0].sort_values("dist").drop_duplicates("ticker")
    df["mid"] = (df["yes_ask"] + 1.0 - df["no_ask"]) / 2.0

    remaining = _ensure_outcomes(df["ticker"].tolist(), open_tickers)
    outcomes = st.session_state.outcomes

    df = df[df["ticker"].isin(outcomes.keys())].copy()
    if df.empty:
        return {"n": 0, "remaining": remaining}

    df["y"] = df["ticker"].map(lambda t: 1.0 if outcomes[t] == "yes" else 0.0)
    df["blend"] = model_weight * df["yes_probability"] + (1 - model_weight) * df["mid"]

    def brier(series):
        return float(((series - df["y"]) ** 2).mean())

    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    df["bucket"] = pd.cut(df["yes_probability"], bins=bins, include_lowest=True)
    table = (
        df.groupby("bucket", observed=True)
        .agg(
            markets=("y", "size"),
            model_avg=("yes_probability", "mean"),
            market_avg=("mid", "mean"),
            actual_yes=("y", "mean"),
        )
        .reset_index()
    )
    table["bucket"] = table["bucket"].astype(str)

    return {
        "n": len(df),
        "remaining": remaining,
        "brier_model": brier(df["yes_probability"]),
        "brier_market": brier(df["mid"]),
        "brier_blend": brier(df["blend"]),
        "table": table,
    }



# ---------------------------- Model verdict (every recorded market) ---------------
VERDICT_MIN_MARKETS = 100    # below this a verdict would just be noise


def _scored_signals(coin, outcomes):
    """Every logged signal for `coin` that belongs to a market whose outcome the worker saved,
    with the YES outcome (y), Kalshi's midpoint (mid) and spread. Empty frame if none."""
    df = pd.DataFrame(load_signal_history(coin))
    if df.empty:
        return df
    for col in ("minutes_left", "yes_probability", "yes_ask", "no_ask"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["market_verified"] = df["market_verified"].fillna(False).astype(bool)
    df = df[df["market_verified"] & df[["minutes_left", "yes_probability", "yes_ask", "no_ask"]]
            .notna().all(axis=1) & df["ticker"].isin(outcomes.keys())].copy()
    if df.empty:
        return df
    df["y"] = df["ticker"].map(lambda t: 1.0 if outcomes[t] == "yes" else 0.0)
    df["mid"] = (df["yes_ask"] + 1.0 - df["no_ask"]) / 2.0
    df["spread"] = df["yes_ask"] + df["no_ask"] - 1.0
    if "created_at" in df.columns:
        df["_t"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df = df.sort_values("_t")
    return df


def _verdict_for_coin(df, weight, checkpoint):
    """Does the model beat Kalshi's price on this coin? One signal per market, taken
    nearest `checkpoint` minutes left, so correlated rows of one market count once."""
    one = df.assign(dist=(df["minutes_left"] - checkpoint).abs())
    one = one[one["dist"] <= 1.0].sort_values("dist").drop_duplicates("ticker")
    n = len(one)
    out = {"markets": n, "all_markets": int(df["ticker"].nunique())}
    if n == 0:
        return out
    one["blend"] = weight * one["yes_probability"] + (1 - weight) * one["mid"]
    se = lambda col: (one[col] - one["y"]) ** 2
    out.update(brier_model=float(se("yes_probability").mean()), brier_market=float(se("mid").mean()),
               brier_blend=float(se("blend").mean()))
    for name, col in (("model", "yes_probability"), ("blend", "blend")):
        gain = se("mid") - se(col)
        sd = gain.std(ddof=1)
        out[f"gain_{name}"] = float(gain.mean())
        out[f"t_{name}"] = float(gain.mean() / (sd / math.sqrt(n))) if n >= 10 and sd and sd > 0 else None
    # when the model was at least 70% sure of the favoured side
    fav = one["yes_probability"].where(one["yes_probability"] >= 0.5, 1 - one["yes_probability"])
    won = ((one["y"] == 1) == (one["yes_probability"] >= 0.5)).astype(float)
    sure = fav >= 0.70
    out["sure_n"] = int(sure.sum())
    if sure.sum():
        out["sure_said"] = float(fav[sure].mean())
        out["sure_won"] = float(won[sure].mean())
    mfav = one["mid"].where(one["mid"] >= 0.5, 1 - one["mid"])
    mwon = ((one["y"] == 1) == (one["mid"] >= 0.5)).astype(float)
    msure = mfav >= 0.70
    if msure.sum():
        out["mkt_sure_said"] = float(mfav[msure].mean())
        out["mkt_sure_won"] = float(mwon[msure].mean())
    return out


def _verdict_text(v):
    n = v.get("markets", 0)
    if n < VERDICT_MIN_MARKETS:
        return f"Collecting data: {n} markets scored, need about {VERDICT_MIN_MARKETS}."
    t = v.get("t_model")
    if t is not None and t >= 2.5 and v["gain_model"] > 0:
        return "The model beats Kalshi's price here."
    if t is not None and t <= -2.5:
        return "The model is WORSE than Kalshi's price here. Don't trust it on this coin."
    return "No measurable difference from Kalshi's price: no proven edge yet."


def _pnl_t(tr):
    """t-stat of the average profit per contract (needs at least 5 trades); 3+ is hard to get by luck."""
    if tr is None or len(tr) < 5:
        return None
    sd = float(tr["pnl"].std(ddof=1))
    return float(tr["pnl"].mean() / (sd / math.sqrt(len(tr)))) if sd > 0 else None


# A written-down test for DOGE, fixed before the data came in: the saved settings are
# profitable on DOGE, shown by at least 100 simulated trades on markets recorded after this
# moment and a t-stat of 3 or more.
WATCH_COIN = "DOGE"
WATCH_START = pd.Timestamp("2026-12-20 13:25", tz="UTC")     # Sun 7:25 AM Chicago
WATCH_TRADES, WATCH_T = 100, 3.0


def _watch_result(tr):
    if tr is None or tr.empty or "_t" not in tr.columns:
        after = pd.DataFrame()
    else:
        after = tr[tr["_t"] >= WATCH_START]
    n = len(after)
    out = {"n": n, "pnl": float(after["pnl"].sum()) if n else 0.0,
           "roi": float(after["pnl"].sum() / after["cost"].sum()) if n else None,
           "t": _pnl_t(after), "win": float(after["won"].mean()) if n else None}
    if n < WATCH_TRADES:
        out["status"] = f"collecting ({n} of {WATCH_TRADES} trades)"
    elif out["t"] is not None and out["t"] >= WATCH_T:
        out["status"] = "PASSED: a real edge on this coin is likely. Confirm on newer markets."
    else:
        out["status"] = "not passed: no clear edge on this coin."
    return out


def _simulate_rules(df, s):
    """What the SAVED settings would have done on every recorded market: the first logged
    moment in each market that cleared the edge bar buys 1 contract; the result is scored
    against the real outcome. (Late rule and order-book depth are not simulated; the fee is
    the unrounded per-contract fee.)"""
    w = s["model_weight"]
    d = df.copy()
    d["blend"] = w * d["yes_probability"] + (1 - w) * d["mid"]
    cross = 0.01 if s.get("live_cross") else 0.0
    rows = []
    for side in ("YES", "NO"):
        ask = d["yes_ask"] if side == "YES" else d["no_ask"]
        prob = d["blend"] if side == "YES" else 1 - d["blend"]
        price = (ask + cross).clip(upper=0.999)
        fee = 0.07 * price * (1 - price)
        edge = prob - price - fee
        need = price.apply(lambda p: required_edge(s["edge_mid"], s["edge_drop"], s["edge_floor"], p))
        ok = ((edge >= need) & (price <= s["max_price"]) & (prob >= s["min_prob"])
              & (d["minutes_left"] >= s["min_minutes_left"]) & (d["spread"] <= s["max_spread"]))
        won = (d["y"] == 1.0) if side == "YES" else (d["y"] == 0.0)
        part = pd.DataFrame({"ticker": d["ticker"], "side": side, "price": price, "fee": fee,
                             "prob": prob, "edge": edge, "won": won.astype(float)})[ok]
        if "_t" in d.columns:
            part["_t"] = d["_t"][ok]
        rows.append(part)
    trades = pd.concat(rows) if rows else pd.DataFrame()
    if trades.empty:
        return trades
    if "_t" in trades.columns:
        trades = trades.sort_values("_t")
    trades = trades.drop_duplicates("ticker")       # one entry per market
    trades["pnl"] = trades["won"] - trades["price"] - trades["fee"]
    trades["cost"] = trades["price"] + trades["fee"]
    return trades




TIMING_WINDOWS = [(12, 15, "Opening: 12-15 min left"), (9, 12, "9-12 min left"),
                  (6, 9, "6-9 min left"), (3, 6, "3-6 min left"), (0, 3, "Closing: 0-3 min left")]


def _timing_table(frames, s):
    """Is the model better, and would the saved settings do better, early in a market than late?
    Pooled over all coins. For each window of the 15 minutes: one reading per market (the first
    in the window) scored model-vs-Kalshi, and the saved settings simulated as if the bot could
    only trade inside that window."""
    rows = []
    for lo, hi, label in TIMING_WINDOWS:
        parts, sim_parts = [], []
        for coin, df in frames.items():
            win = df[(df["minutes_left"] > lo) & (df["minutes_left"] <= hi)]
            if win.empty:
                continue
            first = win.sort_values("minutes_left", ascending=False).drop_duplicates("ticker")
            parts.append(first)
            tr = _simulate_rules(win, s)
            if len(tr):
                sim_parts.append(tr)
        row = {"When in the market": label, "Markets compared": 0, "Brier model": None,
               "Brier Kalshi": None, "t-stat (model)": None, "Trades it would take": 0,
               "Win rate": None, "Return on money risked": None}
        if parts:
            one = pd.concat(parts)
            n = len(one)
            row["Markets compared"] = n
            se_m = (one["yes_probability"] - one["y"]) ** 2
            se_k = (one["mid"] - one["y"]) ** 2
            row["Brier model"], row["Brier Kalshi"] = float(se_m.mean()), float(se_k.mean())
            gain = se_k - se_m
            sd = gain.std(ddof=1)
            if n >= 10 and sd and sd > 0:
                row["t-stat (model)"] = float(gain.mean() / (sd / math.sqrt(n)))
        if sim_parts:
            tr = pd.concat(sim_parts)
            row["Trades it would take"] = len(tr)
            row["Win rate"] = float(tr["won"].mean())
            row["Return on money risked"] = float(tr["pnl"].sum() / tr["cost"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


SHADOW_MIN_MARKETS = 100


def _shadow_table(frames, checkpoint):
    """Live model vs the shadow model (options-implied volatility) vs Kalshi's price, on the
    same markets: one reading per market nearest `checkpoint` minutes left, only readings
    where the shadow model produced a number. Positive t = the first named side is better."""
    rows, pooled = [], []
    for coin, df in frames.items():
        if "shadow_prob" not in df.columns:
            continue
        have = df[df["shadow_prob"].notna()]
        one = _checkpoint_sample(have, checkpoint) if not have.empty else have
        if one.empty:
            continue
        pooled.append(one)
        rows.append(_shadow_row(coin, one))
    if len(pooled) > 1:
        rows.append(_shadow_row("All coins", pd.concat(pooled)))
    return pd.DataFrame(rows)


def _shadow_row(label, one):
    n = len(one)
    se_live = (one["yes_probability"] - one["y"]) ** 2
    se_shadow = (one["shadow_prob"] - one["y"]) ** 2
    se_mkt = (one["mid"] - one["y"]) ** 2

    def t_of(gain):
        sd = gain.std(ddof=1)
        return float(gain.mean() / (sd / math.sqrt(n))) if n >= 10 and sd and sd > 0 else None

    t_live, t_mkt = t_of(se_live - se_shadow), t_of(se_mkt - se_shadow)
    if n < SHADOW_MIN_MARKETS or t_live is None:
        verdict = f"Collecting data: {n} markets, need about {SHADOW_MIN_MARKETS}."
    elif t_live >= 2.5:
        verdict = "The shadow model is better than the live model."
    elif t_live <= -2.5:
        verdict = "The shadow model is worse than the live model."
    else:
        verdict = "No clear difference yet."
    if n >= SHADOW_MIN_MARKETS and t_mkt is not None and t_mkt >= 2.5:
        verdict += " It also beats Kalshi's price."
    return {"Coin": label, "Markets": n, "Brier live model": float(se_live.mean()),
            "Brier shadow": float(se_shadow.mean()), "Brier Kalshi": float(se_mkt.mean()),
            "Shadow vs live (t)": t_live, "Shadow vs Kalshi (t)": t_mkt, "Verdict": verdict}


VARIANT_MIN_MARKETS = 100
VARIANT_T_NEEDED = 3.0           # stricter than 2.5 because several variants are tried
_MIN_PER_YEAR = 365 * 24 * 60
_erf = np.vectorize(math.erf)


def _phi_arr(z):
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))


def _phi_fat_arr(z):
    """Same curve as botcore.phi_fat, for arrays."""
    x = z * math.sqrt(2.0)
    q = 1.0 + x * x / 4.0
    return 0.5 + 0.375 * (x / np.sqrt(q)) * (1.0 - x * x / (12.0 * q))


def _variant_prob(spot, strike, minutes_left, sigma_1m, basis, averaged,
                  mixture=True, fat=False, mult=1.0):
    """Probability YES for arrays of readings. sigma_1m: 1-minute volatility (array or scalar).
    mixture: average over the live model's three volatility scenarios; otherwise one volatility."""
    ml = np.asarray(minutes_left, dtype=float)
    if averaged:
        horizon = np.maximum(ml - 1.0, 0.0) + np.minimum(ml, 1.0) / 3.0
    else:
        horizon = ml
    horizon = np.maximum(horizon, 0.05)
    x = np.log(np.asarray(spot, dtype=float) / np.asarray(strike, dtype=float))
    cdf = _phi_fat_arr if fat else _phi_arr
    sig2 = np.asarray(sigma_1m, dtype=float) ** 2
    if mixture:
        p = sum(w * cdf(x / np.sqrt(sig2 * (m * mult) ** 2 * horizon + basis ** 2))
                for m, w in VOL_SCENARIOS)
    else:
        p = cdf(x / np.sqrt(sig2 * mult ** 2 * horizon + basis ** 2))
    return np.clip(p, 0.02, 0.98)


def _col_or_zero(df, name):
    """A saved column as an array (0 where missing) and a mask of where it really exists."""
    if name not in df.columns:
        return np.zeros(len(df)), np.zeros(len(df), dtype=bool)
    v = pd.to_numeric(df[name], errors="coerce")
    return v.fillna(0.0).to_numpy(), v.notna().to_numpy()


def _adjusted_spot(spot, mode, ml, chg60, btc60, coin):
    """Shift the spot price by a guess at where the recent move carries it. The size (0.5) and
    the 3-minute reach were fixed in advance, not fitted. 'up': a move keeps going; 'down': it
    partly reverses; 'btc': a coin that lags BTC's last-minute move catches up half of the gap."""
    if not mode:
        return spot
    reach = np.minimum(ml, 3.0)
    if mode == "up":
        return spot * np.exp(0.5 * chg60 * reach)
    if mode == "down":
        return spot * np.exp(-0.5 * chg60 * reach)
    if mode == "btc" and coin != "BTC":
        return spot * np.exp(0.5 * (btc60 - chg60))
    return spot


VARIANT_LIST = [
    # name, how to build it from (realized sigma, implied sigma)
    ("Live model, rebuilt", dict(kind="real")),
    ("Live model, volatility x0.8", dict(kind="real", mult=0.8)),
    ("Live model, volatility x1.2", dict(kind="real", mult=1.2)),
    ("Live model, volatility x1.5", dict(kind="real", mult=1.5)),
    ("Single volatility (no scenario mix)", dict(kind="real", mixture=False)),
    ("Fat-tailed live model", dict(kind="real", fat=True)),
    ("Momentum continues (live model + 60s move)", dict(kind="real", mom="up")),
    ("Momentum fades (live model - 60s move)", dict(kind="real", mom="down")),
    ("Alts catch up to BTC's last minute", dict(kind="real", mom="btc")),
    ("Options-implied volatility (shadow)", dict(kind="imp", mixture=False)),
    ("50/50 implied and realized", dict(kind="mix", mixture=False)),
]


def _profit_text(parts):
    """Plain-English result of the saved settings on one variant: dollars made or lost per
    contract traded (1 contract per trade), and the return on money risked."""
    if not parts:
        return "No trades"
    tr = pd.concat(parts)
    if len(tr) < 20:
        return f"Only {len(tr)} trades, too few to say"
    roi, total = _roi(tr), float(tr["pnl"].sum())
    word = "Made" if total >= 0 else "Lost"
    return f"{word} ${abs(total):.2f} on {len(tr)} trades ({roi:+.1%} on money risked)"


def _variants_table(frames, s, checkpoint):
    """Every variant scored on the same markets (one reading per market nearest `checkpoint`
    minutes left). Needs the saved realized and implied volatilities. Returns
    (table, replication_info) where replication_info says how closely the rebuilt live model
    matches the probability the worker actually saved: if it does not match, the variants
    can't be trusted."""
    per_coin, full_rows = {}, {}
    for coin, df in frames.items():
        need = {"realized_vol", "shadow_iv", "btc_price", "strike"}
        if not need.issubset(df.columns):
            continue
        have = df[df["realized_vol"].notna() & df["shadow_iv"].notna()
                  & df["btc_price"].notna() & df["strike"].notna()]
        one = _checkpoint_sample(have, checkpoint) if not have.empty else have
        if not one.empty:
            per_coin[coin] = one
            full_rows[coin] = have
    if not per_coin:
        return pd.DataFrame(), None
    basis_by = s.get("basis_mult", {})
    fat_live = bool(s.get("fat_tails"))
    results, repl, sims = {}, [], {}
    for coin, one in per_coin.items():
        basis = BASIS_SIGMA * basis_by.get(coin, ASSETS[coin]["basis_mult"])
        sig_r = one["realized_vol"].to_numpy() / 100.0 / math.sqrt(_MIN_PER_YEAR)
        sig_i = one["shadow_iv"].to_numpy() / 100.0 / math.sqrt(_MIN_PER_YEAR)
        spot, strike, ml = one["btc_price"].to_numpy(), one["strike"].to_numpy(), one["minutes_left"].to_numpy()
        stored = one["yes_probability"].to_numpy()
        # does this coin's contract average over the last minute? pick what reproduces the saved number
        best = None
        for averaged in (True, False):
            p = _variant_prob(spot, strike, ml, sig_r, basis, averaged, fat=fat_live)
            err = float(np.median(np.abs(p - stored)))
            if best is None or err < best[0]:
                best = (err, averaged)
        err, averaged = best
        p_rb = _variant_prob(spot, strike, ml, sig_r, basis, averaged, fat=fat_live)
        gap = np.abs(p_rb - stored)
        worst_rows = pd.DataFrame({
            "Coin": coin, "Market": one["ticker"].to_numpy(), "Minutes left": ml,
            "Price": spot, "Strike": strike, "Saved volatility %": one["realized_vol"].to_numpy(),
            "Saved probability": stored, "Rebuilt probability": p_rb, "Gap": gap,
            "Averaged contract": averaged}).sort_values("Gap", ascending=False).head(3)
        repl.append((coin, err, len(one), worst_rows))
        y = one["y"].to_numpy()
        mid = one["mid"].to_numpy()
        c60, ok1 = _col_or_zero(one, "spot_chg_60s")
        b60, ok2 = _col_or_zero(one, "btc_chg_60s")
        coin_res = {"y": y, "mid": mid, "live": stored, "mom_ok": ok1 & ok2}
        for name, spec in VARIANT_LIST:
            kind = spec["kind"]
            sigma = sig_r if kind == "real" else (sig_i if kind == "imp" else (sig_r + sig_i) / 2.0)
            coin_res[name] = _variant_prob(_adjusted_spot(spot, spec.get("mom"), ml, c60, b60, coin),
                                           strike, ml, sigma, basis, averaged,
                                           mixture=spec.get("mixture", True),
                                           fat=spec.get("fat", fat_live if kind == "real" else False),
                                           mult=spec.get("mult", 1.0))
        results[coin] = coin_res
        # what the SAVED settings would have earned with each variant's probabilities,
        # on every recorded reading (not just the checkpoint)
        allr = full_rows[coin]
        sa = allr["realized_vol"].to_numpy() / 100.0 / math.sqrt(_MIN_PER_YEAR)
        si = allr["shadow_iv"].to_numpy() / 100.0 / math.sqrt(_MIN_PER_YEAR)
        a_spot, a_strike, a_ml = (allr["btc_price"].to_numpy(), allr["strike"].to_numpy(),
                                  allr["minutes_left"].to_numpy())
        a60, _ = _col_or_zero(allr, "spot_chg_60s")
        ab60, _ = _col_or_zero(allr, "btc_chg_60s")
        for name, spec in [("Live model, as saved", None)] + VARIANT_LIST:
            try:
                if spec is None:
                    trial = allr
                else:
                    kind = spec["kind"]
                    sg = sa if kind == "real" else (si if kind == "imp" else (sa + si) / 2.0)
                    pv = _variant_prob(_adjusted_spot(a_spot, spec.get("mom"), a_ml, a60, ab60, coin),
                                       a_strike, a_ml, sg, basis, averaged,
                                       mixture=spec.get("mixture", True),
                                       fat=spec.get("fat", fat_live if kind == "real" else False),
                                       mult=spec.get("mult", 1.0))
                    trial = allr.assign(yes_probability=pv)
                tr = _simulate_rules(trial, s)
                if len(tr):
                    sims.setdefault(name, []).append(tr)
            except Exception:
                pass
    rows = []
    y_all = np.concatenate([r["y"] for r in results.values()])
    live_all = np.concatenate([r["live"] for r in results.values()])
    mid_all = np.concatenate([r["mid"] for r in results.values()])
    n = len(y_all)
    n_mom = int(sum(int(r["mom_ok"].sum()) for r in results.values()))

    def t_of(gain):
        sd = gain.std(ddof=1)
        return float(gain.mean() / (sd / math.sqrt(len(gain)))) if len(gain) >= 10 and sd > 0 else None

    se_live, se_mid = (live_all - y_all) ** 2, (mid_all - y_all) ** 2
    for name, _spec in VARIANT_LIST:
        pv = np.concatenate([r[name] for r in results.values()])
        se = (pv - y_all) ** 2
        t_live, t_mid = t_of(se_live - se), t_of(se_mid - se)
        needs_mom = bool(_spec.get("mom"))
        if needs_mom and n_mom < VARIANT_MIN_MARKETS:
            verdict = (f"Collecting momentum data: {n_mom} markets so far, need about "
                       f"{VARIANT_MIN_MARKETS}.")
        elif n < VARIANT_MIN_MARKETS:
            verdict = f"Collecting data: {n} markets, need about {VARIANT_MIN_MARKETS}."
        elif t_mid is not None and t_mid >= VARIANT_T_NEEDED:
            verdict = "Beats Kalshi's price. Confirm on newer markets."
        elif t_live is not None and t_live >= VARIANT_T_NEEDED:
            verdict = "Beats the live model."
        elif t_live is not None and t_live <= -VARIANT_T_NEEDED:
            verdict = "Worse than the live model."
        else:
            verdict = "No clear difference."
        if n < VARIANT_MIN_MARKETS or (needs_mom and n_mom < VARIANT_MIN_MARKETS):
            better = "Not enough data yet"
        elif name == "Live model, rebuilt":
            better = "Same model"
        elif t_live is not None and t_live >= VARIANT_T_NEEDED:
            better = "Yes, clearly"
        elif t_live is not None and t_live <= -VARIANT_T_NEEDED:
            better = "No, clearly worse"
        elif t_live is not None and t_live > 0:
            better = "Slightly, but could be luck"
        else:
            better = "No, not better"
        row = {"Variant": name, "Markets": n, "Better than live model?": better,
               "Profit if traded": ("Collecting momentum data" if needs_mom and n_mom < VARIANT_MIN_MARKETS
                                    else _profit_text(sims.get(name))),
               "Brier (all coins)": float(se.mean()),
               "vs live model (t)": t_live, "vs Kalshi (t)": t_mid, "Verdict": verdict}
        for coin in ASSETS:
            r = results.get(coin)
            row[coin] = float(((r[name] - r["y"]) ** 2).mean()) if r is not None else None
        rows.append(row)
    ref = {"Variant": "Live model, as saved", "Markets": n, "Better than live model?": "(this is the live model)",
           "Profit if traded": _profit_text(sims.get("Live model, as saved")),
           "Brier (all coins)": float(se_live.mean()),
           "vs live model (t)": None, "vs Kalshi (t)": t_of(se_mid - se_live), "Verdict": "Reference"}
    ref2 = {"Variant": "Kalshi price", "Markets": n, "Better than live model?": "(the market's own price)",
            "Profit if traded": "—",
            "Brier (all coins)": float(se_mid.mean()),
            "vs live model (t)": t_of(se_live - se_mid), "vs Kalshi (t)": None, "Verdict": "Reference"}
    for coin in ASSETS:
        r = results.get(coin)
        ref[coin] = float(((r["live"] - r["y"]) ** 2).mean()) if r is not None else None
        ref2[coin] = float(((r["mid"] - r["y"]) ** 2).mean()) if r is not None else None
    return pd.DataFrame([ref2, ref] + rows), repl


EDGE_JUMP = 0.04           # an edge that grew this much in the last minute counts as "sudden"
PATTERN_MIN_TRADES = 30


def _edge_pattern_table(frames, s):
    """Do edges that appear suddenly lose, compared with edges that were already there a
    minute earlier? For every recorded reading the saved settings would have entered, look
    at the reading about 60 seconds before in the same market. Rows (pooled over coins, one
    entry per market and row): edges that jumped >= 4 points in the last minute; edges that
    did not; and the rule 'only enter once the edge has held for a minute'."""
    w = s["model_weight"]
    cross = 0.01 if s.get("live_cross") else 0.0
    entries = {"sudden": [], "gradual": [], "held": []}
    for coin, df in frames.items():
        d = df.copy()
        d["blend"] = w * d["yes_probability"] + (1 - w) * d["mid"]
        per_side = {}
        for side in ("YES", "NO"):
            ask = d["yes_ask"] if side == "YES" else d["no_ask"]
            prob = d["blend"] if side == "YES" else 1 - d["blend"]
            price = (ask + cross).clip(upper=0.999)
            fee = 0.07 * price * (1 - price)
            edge = prob - price - fee
            need = price.apply(lambda p: required_edge(s["edge_mid"], s["edge_drop"], s["edge_floor"], p))
            ok = ((edge >= need) & (price <= s["max_price"]) & (prob >= s["min_prob"])
                  & (d["minutes_left"] >= s["min_minutes_left"]) & (d["spread"] <= s["max_spread"]))
            won = (d["y"] == 1.0) if side == "YES" else (d["y"] == 0.0)
            per_side[side] = pd.DataFrame({"ticker": d["ticker"], "ml": d["minutes_left"], "price": price,
                                           "fee": fee, "prob": prob, "edge": edge, "ok": ok,
                                           "won": won.astype(float)})
        for side, x in per_side.items():
            x = x.sort_values(["ticker", "ml"], ascending=[True, False])
            for ticker, g in x.groupby("ticker", sort=False):
                ml, edge, ok = g["ml"].to_numpy(), g["edge"].to_numpy(), g["ok"].to_numpy()
                got = {}
                for i in np.flatnonzero(ok):
                    j = np.flatnonzero(np.abs(ml - (ml[i] + 1.0)) <= 0.35)      # reading ~60s earlier
                    if len(j) == 0:
                        continue
                    j = j[np.argmin(np.abs(ml[j] - (ml[i] + 1.0)))]
                    key = "sudden" if edge[i] - edge[j] >= EDGE_JUMP else "gradual"
                    if key not in got:
                        got[key] = g.iloc[i]
                    if ok[j] and "held" not in got:
                        got["held"] = g.iloc[i]
                for key, row in got.items():
                    entries[key].append(row)
    labels = {"sudden": "Edge jumped 4+ points in the last minute",
              "gradual": "Edge grew slowly or was already there",
              "held": "Only enter after the edge held for a minute"}
    rows = []
    for key, label in labels.items():
        tr = pd.DataFrame(entries[key])
        n = len(tr)
        row = {"Kind of edge": label, "Trades": n, "Model said (win chance)": None,
               "Actually won": None, "Return on money risked": None, "Plain English": ""}
        if n:
            cost = (tr["price"] + tr["fee"]).sum()
            pnl = (tr["won"] - tr["price"] - tr["fee"]).sum()
            row["Model said (win chance)"] = float(tr["prob"].mean())
            row["Actually won"] = float(tr["won"].mean())
            row["Return on money risked"] = float(pnl / cost) if cost > 0 else None
            if n < PATTERN_MIN_TRADES:
                row["Plain English"] = f"Only {n} trades, too few to say."
            else:
                gap = row["Model said (win chance)"] - row["Actually won"]
                row["Plain English"] = (
                    f"Would have {'made' if pnl >= 0 else 'lost'} ${abs(pnl):.2f} on {n} trades. "
                    + ("Won about as often as the model said." if abs(gap) < 0.05 else
                       f"Won {gap:.0%} less often than the model said." if gap > 0 else
                       f"Won {-gap:.0%} more often than the model said."))
        rows.append(row)
    return pd.DataFrame(rows)


# A second written-down test, fixed before its data came in (Sun 8:00 AM Chicago): buying
# the favourite when Kalshi prices it at 90% or more, with 3 to 9 minutes left, makes money.
FAV_START = pd.Timestamp("2026-12-20 14:00", tz="UTC")
FAV_CONTRACTS, FAV_T = 100, 3.0


def _favourite_watch(frames, cross):
    """One reading per market (nearest 6 minutes left, inside 3-9), on markets recorded after
    FAV_START; buy the favourite at its ask (+crossing cost) when that price is 90%-99.5%,
    hold to the result, fees included."""
    parts = []
    for coin, df in frames.items():
        if "_t" not in df.columns:
            continue
        d = df[(df["_t"] >= FAV_START) & (df["minutes_left"] >= 3) & (df["minutes_left"] < 9)
               & df["mid"].notna() & df["y"].notna()].copy()
        if d.empty:
            continue
        d["_gap"] = (d["minutes_left"] - 6.0).abs()
        d = d.sort_values("_gap").drop_duplicates("ticker")
        yes_fav = d["mid"] >= 0.5
        ask = pd.to_numeric(np.where(yes_fav, d["yes_ask"], d["no_ask"]), errors="coerce")
        price = np.minimum(ask + cross, 0.999)
        won = np.where(yes_fav, d["y"] == 1.0, d["y"] == 0.0).astype(float)
        parts.append(pd.DataFrame({"price": price, "won": won, "fee": 0.07 * price * (1 - price)}))
    allr = pd.concat(parts).dropna() if parts else pd.DataFrame(columns=["price", "won", "fee"])
    allr = allr[(allr["price"] >= 0.90) & (allr["price"] < 0.995)]
    n = len(allr)
    out = {"n": n, "pnl": 0.0, "roi": None, "t": None, "win": None, "break_even": None}
    if n:
        pnl = allr["won"] - allr["price"] - allr["fee"]
        cost = allr["price"] + allr["fee"]
        out.update({"pnl": float(pnl.sum()), "roi": float(pnl.sum() / cost.sum()),
                    "win": float(allr["won"].mean()), "break_even": float(cost.mean()),
                    "t": _pnl_t(pd.DataFrame({"pnl": pnl}))})
    if n < FAV_CONTRACTS:
        out["status"] = f"collecting ({n} of {FAV_CONTRACTS} contracts)"
    elif out["t"] is not None and out["t"] >= FAV_T:
        out["status"] = "PASSED: Kalshi's high favourites look underpriced. Confirm again before acting."
    else:
        out["status"] = "not passed: no clear edge."
    return out


FLOW_MIN_TRADES, FLOW_T = 100, 3.0
FLOW_RULES = [("Follow trade flow", "flow", +1), ("Fade trade flow", "flow", -1),
              ("Follow the order book", "book", +1), ("Fade the order book", "book", -1)]


def _order_flow_table(frames, cross):
    """Rules fixed in advance. Trade flow: net contracts taken as YES minus as NO over the last
    3 minutes, 'strong' = in the top quarter of that coin's own readings. Order book: more than
    75% of the resting buy interest on one side (imbalance beyond 0.5). Each rule buys at the
    ask (+ crossing cost) at the first strong reading per market with 2-12 minutes left, and
    holds to the result. 'Fade' buys the other side."""
    entries = {name: [] for name, _, _ in FLOW_RULES}
    seen_cols = False
    for coin, df in frames.items():
        if "flow_180s" not in df.columns and "book_imb" not in df.columns:
            continue
        seen_cols = True
        d = df[(df["minutes_left"] >= 2) & (df["minutes_left"] < 12) & df["y"].notna()].copy()
        if d.empty:
            continue
        d = d.sort_values(["ticker", "minutes_left"], ascending=[True, False])
        for name, kind, sign in FLOW_RULES:
            if kind == "flow":
                if "flow_180s" not in d.columns:
                    continue
                v = pd.to_numeric(d["flow_180s"], errors="coerce")
                vol = pd.to_numeric(d["trade_vol_180s"], errors="coerce") if "trade_vol_180s" in d.columns \
                    else pd.Series(0.0, index=d.index)
                active = v[(vol >= 5)]
                if len(active) < 40:
                    continue
                cut = float(active.abs().quantile(0.75))
                strong = (v.abs() >= max(cut, 5.0)) & (vol >= 5)
            else:
                if "book_imb" not in d.columns:
                    continue
                v = pd.to_numeric(d["book_imb"], errors="coerce")
                strong = v.abs() >= 0.5
            x = d[strong & v.notna()].drop_duplicates("ticker")
            if x.empty:
                continue
            toward_yes = (v.loc[x.index] > 0) if sign > 0 else (v.loc[x.index] < 0)
            ask = pd.to_numeric(np.where(toward_yes, x["yes_ask"], x["no_ask"]), errors="coerce")
            price = np.minimum(ask + cross, 0.999)
            won = np.where(toward_yes, x["y"] == 1.0, x["y"] == 0.0).astype(float)
            entries[name].append(pd.DataFrame({"price": price, "won": won,
                                               "fee": 0.07 * price * (1 - price)}))
    if not seen_cols:
        return None
    rows = []
    for name, _, _ in FLOW_RULES:
        tr = pd.concat(entries[name]).dropna() if entries[name] else pd.DataFrame(columns=["price", "won", "fee"])
        n = len(tr)
        row = {"Rule": name, "Trades": n, "Won": None, "Needed to break even": None,
               "Return on money risked": None, "t-stat": None, "Plain English": ""}
        if n:
            pnl = tr["won"] - tr["price"] - tr["fee"]
            cost = tr["price"] + tr["fee"]
            row.update({"Won": float(tr["won"].mean()), "Needed to break even": float(cost.mean()),
                        "Return on money risked": float(pnl.sum() / cost.sum()),
                        "t-stat": _pnl_t(pd.DataFrame({"pnl": pnl}))})
            tv = row["t-stat"]
            if n < FLOW_MIN_TRADES:
                row["Plain English"] = f"Collecting: {n} of {FLOW_MIN_TRADES} trades."
            elif tv is not None and tv >= FLOW_T:
                row["Plain English"] = (f"Possible edge: {row['Return on money risked']:+.1%} on {n} trades. "
                                        "Confirm on newer markets.")
            elif tv is not None and tv <= -FLOW_T:
                row["Plain English"] = f"Clearly loses: {row['Return on money risked']:+.1%}."
            else:
                row["Plain English"] = f"No clear edge ({row['Return on money risked']:+.1%} on {n} trades)."
        else:
            row["Plain English"] = f"Collecting: 0 of {FLOW_MIN_TRADES} trades."
        rows.append(row)
    return pd.DataFrame(rows)


BIAS_BUCKETS = [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 0.995)]
BIAS_MIN_TRADES = 30
BIAS_T_NEEDED = 3.0


def _price_bias_table(frames, lo, hi, cross):
    """No model at all: buy whichever side Kalshi calls the favourite, at its ask (plus the
    crossing cost), hold to the result, and see how it did by price. One reading per market,
    the one nearest the middle of the window. Fees included."""
    rows = []
    for coin, df in frames.items():
        d = df[(df["minutes_left"] >= lo) & (df["minutes_left"] < hi)
               & df["mid"].notna() & df["y"].notna()].copy()
        if d.empty:
            continue
        d["_gap"] = (d["minutes_left"] - (lo + hi) / 2.0).abs()
        d = d.sort_values("_gap").drop_duplicates("ticker")
        yes_fav = d["mid"] >= 0.5
        ask = pd.to_numeric(np.where(yes_fav, d["yes_ask"], d["no_ask"]), errors="coerce")
        price = np.minimum(ask + cross, 0.999)
        won = np.where(yes_fav, d["y"] == 1.0, d["y"] == 0.0).astype(float)
        fee = 0.07 * price * (1 - price)
        rows.append(pd.DataFrame({"price": price, "won": won, "fee": fee}))
    if not rows:
        return pd.DataFrame()
    allr = pd.concat(rows).dropna()
    out = []
    for blo, bhi in BIAS_BUCKETS:
        b = allr[(allr["price"] >= blo) & (allr["price"] < bhi)]
        n = len(b)
        label = f"{blo:.0%}-{min(bhi, 0.99):.0%}" if bhi < 0.99 else f"{blo:.0%}+"
        row = {"Price paid": label, "Trades": n, "Avg price": None, "Won": None,
               "Needed to break even": None, "Profit per contract": None,
               "Return on money risked": None, "t-stat": None, "Plain English": ""}
        if n:
            pnl = b["won"] - b["price"] - b["fee"]
            cost = (b["price"] + b["fee"])
            se = pnl.std(ddof=1) / math.sqrt(n) if n > 1 else None
            tstat = float(pnl.mean() / se) if se and se > 0 else None
            row.update({"Avg price": float(b["price"].mean()), "Won": float(b["won"].mean()),
                        "Needed to break even": float(cost.mean()),
                        "Profit per contract": float(pnl.mean()),
                        "Return on money risked": float(pnl.sum() / cost.sum()),
                        "t-stat": tstat})
            if n < BIAS_MIN_TRADES:
                row["Plain English"] = f"Only {n} trades, too few to say."
            elif tstat is not None and tstat >= BIAS_T_NEEDED:
                row["Plain English"] = (f"Possible edge: made ${pnl.sum():.2f} on {n} contracts "
                                        f"({row['Return on money risked']:+.1%}). Check it again on newer markets.")
            elif tstat is not None and tstat <= -BIAS_T_NEEDED:
                row["Plain English"] = f"Clearly loses: {row['Return on money risked']:+.1%} after fees."
            else:
                row["Plain English"] = (f"No clear edge ({row['Return on money risked']:+.1%} "
                                        f"on {n} contracts).")
        out.append(row)
    return pd.DataFrame(out)


def _cost_summary(trades):
    """What fees did to your real (LIVE) results."""
    done = [t for t in trades or []
            if str(t.get("mode", "")).upper() == "LIVE" and t.get("status") in ("WON", "LOST")]
    if not done:
        return None
    fees = sum(float(t.get("estimated_fee") or 0.0) for t in done)
    pnl = sum(float(t.get("pnl") or 0.0) for t in done)
    contracts = sum(int(t.get("contracts") or 0) for t in done)
    return {"trades": len(done), "contracts": contracts, "fees": fees, "pnl": pnl,
            "before_fees": pnl + fees}


SUGGEST_MIN_TOTAL = 300      # scored markets (all coins) before any settings suggestion
SUGGEST_MIN_COIN = 100       # scored markets for one coin before a per-coin suggestion
SUGGEST_MIN_TRADES = 60      # what-if trades needed before the edge / price what-ifs count


def _build_suggestions(s, coins, frames, samples, sims):
    """Overall verdict, what-if tables and a list of concrete settings changes. Every
    suggestion is gated on enough data; with too little it says so instead of guessing."""
    out = {"suggestions": [], "whatif_edge": None, "whatif_price": None, "overall": None}
    scored = {c["coin"]: c for c in coins}
    total = sum(v.get("markets", 0) for v in coins)
    pooled = pd.concat(samples.values()) if samples else pd.DataFrame()
    all_trades = pd.concat(sims.values()) if sims else pd.DataFrame()
    roi_now = _roi(all_trades) if len(all_trades) else None

    # ---- overall verdict ----
    if total < SUGGEST_MIN_TOTAL:
        out["overall"] = ("info", f"Collecting data: {total} markets scored so far. Suggestions "
                                  f"start at about {SUGGEST_MIN_TOTAL}.")
    else:
        beats = [v["coin"] for v in coins if v.get("markets", 0) >= SUGGEST_MIN_COIN
                 and v.get("t_model") is not None and v["t_model"] >= 2.5 and v["gain_model"] > 0]
        worse = [v["coin"] for v in coins if v.get("markets", 0) >= SUGGEST_MIN_COIN
                 and v.get("t_model") is not None and v["t_model"] <= -2.5]
        bits = []
        if beats:
            bits.append("model beats Kalshi's price on " + ", ".join(beats))
        if worse:
            bits.append("model is worse than Kalshi's price on " + ", ".join(worse))
        if not beats and not worse:
            bits.append("model is not measurably better or worse than Kalshi's price on any coin")
        money = ""
        if roi_now is not None and len(all_trades) >= SUGGEST_MIN_TRADES:
            money = (f" Your saved settings would have returned {roi_now:+.1%} on money risked over "
                     f"{len(all_trades)} simulated trades.")
        kind = "good" if beats and not worse and (roi_now or 0) > 0 else \
               "bad" if (roi_now is not None and roi_now < 0 and not beats) else "mixed"
        txt = "; ".join(bits)
        out["overall"] = (kind, txt[0].upper() + txt[1:] + "." + money)

    if total < SUGGEST_MIN_TOTAL or pooled.empty:
        return out
    sugg = out["suggestions"]

    # ---- 1. model weight ----
    w_now = s["model_weight"]
    bad = {v["coin"] for v in coins if v.get("t_model") is not None and v["t_model"] <= -2.5
           and v.get("markets", 0) >= SUGGEST_MIN_COIN}
    keep = [c for c in samples if c not in bad]
    pooled = pd.concat([samples[c] for c in keep]) if keep else pooled   # coins you'd switch off don't set the weight
    w_best, b_best = _best_weight(pooled)
    b_now = _brier(w_now * pooled["yes_probability"] + (1 - w_now) * pooled["mid"], pooled["y"])
    gain = (b_now - b_best) / b_now if b_now > 0 else 0.0
    if abs(w_best - w_now) >= 0.10 and gain >= 0.01:
        why = (f"On {len(pooled)} scored markets"
               + (f" (without {', '.join(sorted(bad))})" if bad else "")
               + f" the most accurate blend uses {w_best:.0%} model "
               f"(Brier {b_best:.4f} vs {b_now:.4f} now, {gain:.1%} better).")
        if w_best == 0:
            why = "The model added nothing over Kalshi's price: " + why
        sugg.append({"Setting": "Model weight", "Now": f"{w_now:.0%}",
                     "Suggested": f"{w_best:.0%}", "Why": why})

    # ---- 2. per-coin uncertainty and live switch ----
    for coin, one in samples.items():
        v = scored[coin]
        if len(one) < SUGGEST_MIN_COIN:
            continue
        k, _b = _best_stretch(one)
        cur = float(s["basis_mult"].get(coin, ASSETS[coin].get("basis_mult", 1.0)))
        if k <= 0.85:
            factor = min(2.0, round((1 / k) * 4) / 4)
            sugg.append({"Setting": f"{coin} model uncertainty", "Now": f"{cur:g}x",
                         "Suggested": f"raise, try {min(8.0, cur * factor):g}x",
                         "Why": (f"The model is overconfident on {coin}: its probabilities fit best "
                                 f"when pulled toward 50% (stretch {k:.2f}). Change one coin at a "
                                 f"time and re-check after 2 days. (A step of at most 2x at a time.)")})
        elif k >= 1.25:
            factor = min(2.0, round(k * 4) / 4)
            sugg.append({"Setting": f"{coin} model uncertainty", "Now": f"{cur:g}x",
                         "Suggested": f"lower, try {max(0.5, cur / factor):g}x",
                         "Why": (f"The model is underconfident on {coin} (stretch {k:.2f}): reality "
                                 f"is more decisive than it says.")})
        tr = sims.get(coin)
        r = _roi(tr) if tr is not None and len(tr) else None
        if v.get("t_model") is not None and v["t_model"] <= -2.5:
            sugg.append({"Setting": f"{coin} live trading", "Now": "check Coins allowed live",
                         "Suggested": "turn off (paper only)",
                         "Why": (f"The model is clearly worse than Kalshi's price on {coin} "
                                 f"(t-stat {v['t_model']:.1f} over {v['markets']} markets).")})
        elif r is not None and len(tr) >= 40 and r < -0.05:
            sugg.append({"Setting": f"{coin} live trading", "Now": "check Coins allowed live",
                         "Suggested": "turn off (paper only)",
                         "Why": (f"Your saved settings would have lost {abs(r):.1%} on money risked "
                                 f"over {len(tr)} simulated {coin} trades.")})

    # ---- 3. edge bar and price cap what-ifs (all coins together) ----
    def run(settings):
        parts = [_simulate_rules(frames[c], settings) for c in frames]
        parts = [p for p in parts if len(p)]
        return pd.concat(parts) if parts else pd.DataFrame()

    rows = []
    for mult in (0.5, 1.0, 1.5, 2.0, 3.0):
        tr = run(dict(s, edge_mid=min(0.10, s["edge_mid"] * mult)))
        rows.append({"Edge needed at 50c": f"{s['edge_mid'] * mult:.2%}" + (" (now)" if mult == 1.0 else ""),
                     "Trades": len(tr), "Win rate": float(tr["won"].mean()) if len(tr) else None,
                     "Return on money risked": _roi(tr), "_roi": _roi(tr), "_mult": mult})
    out["whatif_edge"] = pd.DataFrame(rows)
    rows = []
    for cap in (0.85, 0.90, 0.94, 0.97):
        tr = run(dict(s, max_price=cap))
        rows.append({"Highest price to pay": f"{cap:.0%}" + (" (now)" if abs(cap - s["max_price"]) < 0.005 else ""),
                     "Trades": len(tr), "Win rate": float(tr["won"].mean()) if len(tr) else None,
                     "Return on money risked": _roi(tr), "_roi": _roi(tr), "_cap": cap})
    out["whatif_price"] = pd.DataFrame(rows)

    base = out["whatif_edge"].loc[out["whatif_edge"]["_mult"] == 1.0, "_roi"].iloc[0]
    ok = out["whatif_edge"][(out["whatif_edge"]["Trades"] >= SUGGEST_MIN_TRADES)
                            & out["whatif_edge"]["_roi"].notna()]
    if len(ok) and base is not None and base == base:
        top = ok.sort_values("_roi", ascending=False).iloc[0]
        if top["_mult"] != 1.0 and top["_roi"] - base >= 0.02:
            sugg.append({"Setting": "Edge needed at a 50c contract",
                         "Now": f"{s['edge_mid']:.2%}",
                         "Suggested": f"{min(0.10, s['edge_mid'] * top['_mult']):.2%}",
                         "Why": (f"On the recorded markets this returned {top['_roi']:+.1%} vs "
                                 f"{base:+.1%} now ({int(top['Trades'])} trades). It was picked "
                                 f"from 5 options on the same data, so expect less in real life.")})
    capnow = out["whatif_price"]
    ok = capnow[(capnow["Trades"] >= SUGGEST_MIN_TRADES) & capnow["_roi"].notna()]
    nowrow = capnow[capnow["Highest price to pay"].str.contains("now")]
    if len(ok) and len(nowrow) and nowrow["_roi"].iloc[0] == nowrow["_roi"].iloc[0]:
        top = ok.sort_values("_roi", ascending=False).iloc[0]
        if abs(top["_cap"] - s["max_price"]) >= 0.005 and top["_roi"] - nowrow["_roi"].iloc[0] >= 0.02:
            sugg.append({"Setting": "Highest price to pay", "Now": f"{s['max_price']:.0%}",
                         "Suggested": f"{top['_cap']:.0%}",
                         "Why": (f"Returned {top['_roi']:+.1%} vs {nowrow['_roi'].iloc[0]:+.1%} "
                                 f"now ({int(top['Trades'])} trades). Same caveat: chosen on the "
                                 f"same data it was tested on.")})
    return out


def _checkpoint_sample(df, checkpoint):
    one = df.assign(dist=(df["minutes_left"] - checkpoint).abs())
    return one[one["dist"] <= 1.0].sort_values("dist").drop_duplicates("ticker")


def _brier(prob, y):
    return float(((prob - y) ** 2).mean())


def _best_weight(sample):
    """Blend weight (0..1) with the lowest Brier score, and the score at that weight."""
    best = None
    for i in range(21):
        w = i / 20
        b = _brier(w * sample["yes_probability"] + (1 - w) * sample["mid"], sample["y"])
        if best is None or b < best[1] - 1e-12:
            best = (w, b)
    return best


def _best_stretch(sample):
    """k that makes the model's probabilities best fit reality: p' = sigmoid(k * logit(p)).
    k < 1: the model is overconfident (shrink toward 50%); k > 1: underconfident."""
    p = sample["yes_probability"].clip(0.001, 0.999)
    z = np.log(p / (1 - p))
    best = None
    for i in range(0, 27):
        k = 0.3 + 0.05 * i
        b = _brier(1 / (1 + np.exp(-k * z)), sample["y"])
        if best is None or b < best[1] - 1e-12:
            best = (round(k, 2), b)
    return best


def _roi(tr):
    return float(tr["pnl"].sum() / tr["cost"].sum()) if len(tr) and tr["cost"].sum() > 0 else None


@st.cache_data(ttl=300, show_spinner="Scoring every recorded market...")
def compute_model_verdicts(settings_json, checkpoint, checkpoint2=None):
    """Per-coin verdicts, the what-if profit of the saved settings, and a calibration curve."""
    s = json.loads(settings_json)
    outcomes, err = load_market_results()
    if err or not outcomes:
        return {"error": err, "stored": len(outcomes)}
    coins, sim_rows, curve = [], [], []
    frames, samples, sims = {}, {}, {}
    for coin in ASSETS:
        df = _scored_signals(coin, outcomes)
        v = _verdict_for_coin(df, s["model_weight"], checkpoint) if not df.empty else {"markets": 0}
        v["coin"] = coin
        coins.append(v)
        if df.empty:
            continue
        frames[coin] = df
        samples[coin] = _checkpoint_sample(df, checkpoint)
        tr = _simulate_rules(df, s)
        sims[coin] = tr
        sim_rows.append({
            "Coin": coin, "Markets recorded": v["all_markets"], "Trades it would take": len(tr),
            "Win rate": float(tr["won"].mean()) if len(tr) else None,
            "Model said": float(tr["prob"].mean()) if len(tr) else None,
            "Avg P/L per contract": float(tr["pnl"].mean()) if len(tr) else None,
            "Total P/L (1 contract each)": float(tr["pnl"].sum()) if len(tr) else 0.0,
            "Return on money risked": float(tr["pnl"].sum() / tr["cost"].sum()) if len(tr) else None,
            "t-stat": _pnl_t(tr),
        })
        one = df.assign(dist=(df["minutes_left"] - checkpoint).abs())
        one = one[one["dist"] <= 1.0].sort_values("dist").drop_duplicates("ticker")
        for label, col in (("Model", "yes_probability"), ("Kalshi price", "mid")):
            p = one[col]
            fav = p.where(p >= 0.5, 1 - p)
            won = ((one["y"] == 1) == (p >= 0.5)).astype(float)
            curve.append(pd.DataFrame({"who": label, "said": fav, "won": won}))
    watch = _watch_result(sims.get(WATCH_COIN))
    curve_df = pd.concat(curve) if curve else pd.DataFrame()
    if not curve_df.empty:
        curve_df["bucket"] = pd.cut(curve_df["said"], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001],
                                    labels=["50-60%", "60-70%", "70-80%", "80-90%", "90-100%"],
                                    include_lowest=True)
        curve_df = (curve_df.groupby(["who", "bucket"], observed=True)
                    .agg(said=("said", "mean"), won=("won", "mean"), n=("won", "size")).reset_index())
        curve_df = curve_df[curve_df["n"] >= 5]
        curve_df["bucket"] = curve_df["bucket"].astype(str)
    extra = _build_suggestions(s, coins, frames, samples, sims)
    timing = _timing_table(frames, s) if frames else pd.DataFrame()
    try:
        pattern = _edge_pattern_table(frames, s) if frames else pd.DataFrame()
    except Exception:
        pattern = pd.DataFrame()
    bias, favwatch = {}, None
    try:
        flow_tbl = _order_flow_table(frames, 0.01 if s.get("live_cross") else 0.0) if frames else None
    except Exception:
        flow_tbl = None
    try:
        cross = 0.01 if s.get("live_cross") else 0.0
        for label, (lo, hi) in {"12-15 min left": (12, 15), "9-12 min left": (9, 12),
                                "6-9 min left": (6, 9), "3-6 min left": (3, 6),
                                "0-3 min left": (0, 3)}.items():
            bias[label] = _price_bias_table(frames, lo, hi, cross) if frames else pd.DataFrame()
        try:
            favwatch = _favourite_watch(frames, cross) if frames else None
        except Exception:
            favwatch = None
    except Exception:
        bias = {}
    shadow = _shadow_table(frames, checkpoint2 or checkpoint) if frames else pd.DataFrame()
    shadow_columns = any("shadow_prob" in df.columns for df in frames.values())
    realized_columns = any("realized_vol" in df.columns for df in frames.values())
    momentum_columns = any("spot_chg_60s" in df.columns for df in frames.values())
    try:
        variants, replication = _variants_table(frames, s, checkpoint2 or checkpoint) if frames else (pd.DataFrame(), None)
    except Exception as exc:    # an analysis problem must never take the whole verdict down
        variants, replication = pd.DataFrame(), f"error: {exc}"
    return {"error": None, "stored": len(outcomes), "coins": coins,
            "sim": pd.DataFrame(sim_rows), "curve": curve_df, "timing": timing,
            "shadow": shadow, "shadow_columns": shadow_columns,
            "variants": variants, "replication": replication, "pattern": pattern,
            "momentum_columns": momentum_columns, "bias": bias, "watch": watch, "favwatch": favwatch, "flow": flow_tbl,
            "realized_columns": realized_columns, **extra}


def _recommendation(res, cost):
    """One verdict that weighs every question above. Returns (kind, headline, [(icon, line)])."""
    lines, found, waiting = [], [], 0

    def add(icon, text):
        lines.append((icon, text))

    # 1 model vs Kalshi
    scored = [v for v in res["coins"] if v.get("markets", 0) >= VERDICT_MIN_MARKETS]
    beats = [v["coin"] for v in scored if v.get("t_model") is not None and v["t_model"] >= 2.5 and v["gain_model"] > 0]
    worse = [v["coin"] for v in scored if v.get("t_model") is not None and v["t_model"] <= -2.5]
    if not scored:
        waiting += 1; add("⏳", "Model vs Kalshi: still collecting data.")
    elif beats:
        found.append("model beats Kalshi on " + ", ".join(beats))
        add("✅", "Model vs Kalshi: beats the price on " + ", ".join(beats) + ".")
    elif worse:
        add("❌", "Model vs Kalshi: worse than the price on " + ", ".join(worse) + "; no coin beats it.")
    else:
        add("❌", "Model vs Kalshi: no coin is measurably better than the market's own price.")

    # 2 simulated results of saved settings
    sim = res.get("sim")
    if sim is not None and not sim.empty and int(sim["Trades it would take"].sum()) >= 30:
        n = sim["Trades it would take"].astype(float)
        roi = (pd.to_numeric(sim["Return on money risked"], errors="coerce").fillna(0) * n).sum() / n.sum()
        add("✅" if roi > 0.02 else "❌",
            f"Your saved settings on past markets: {roi:+.1%} on money risked over {int(n.sum())} simulated trades.")
    else:
        waiting += 1; add("⏳", "Your saved settings on past markets: too few simulated trades.")

    # 3 settings suggestions
    sugg = res.get("suggestions") or []
    if sugg:
        add("⚠️", "Suggested changes: " + "; ".join(f"{r['Setting']} {r['Now']} to {r['Suggested']}" for r in sugg) + ".")
    else:
        add("ℹ️", "Suggested changes: none; no tested setting beats the current ones.")

    # 4 calibration
    curve = res.get("curve")
    if curve is not None and not curve.empty:
        def over(who):
            c = curve[(curve["who"] == who) & (curve["said"] >= 0.7)]
            return float(((c["said"] - c["won"]) * c["n"]).sum() / c["n"].sum()) if len(c) and c["n"].sum() else None
        m, k = over("Model"), over("Kalshi price")
        if m is not None and k is not None:
            if m - k > 0.03:
                add("❌", f"Calibration: when the model is 70%+ sure it is overconfident by {m:.0%}; Kalshi is off by {k:+.0%}.")
            else:
                add("ℹ️", "Calibration: at 70%+ the model's confidence is about as honest as Kalshi's.")

    # 5 timing
    tim = res.get("timing")
    if tim is not None and not tim.empty:
        good = tim[(pd.to_numeric(tim["t-stat (model)"], errors="coerce") >= 2.5)
                   & (pd.to_numeric(tim["Return on money risked"], errors="coerce") > 0)]
        if len(good):
            found.append("model beats Kalshi " + ", ".join(good["When in the market"].astype(str)))
            add("✅", "Early vs late: the model beats Kalshi in " + ", ".join(good["When in the market"].astype(str)) + ".")
        else:
            add("❌", "Early vs late: no part of the 15 minutes shows an edge.")

    # 6 shadow
    sh = res.get("shadow")
    if sh is not None and not sh.empty and (sh["Coin"] == "All coins").any():
        tv = pd.to_numeric(sh[sh["Coin"] == "All coins"].iloc[0]["Shadow vs live (t)"], errors="coerce")
        if tv != tv:
            waiting += 1; add("⏳", "Shadow model: still collecting data.")
        elif tv >= 2.5:
            found.append("options-implied volatility beats the live model")
            add("✅", "Shadow model: options-implied volatility beats the live model.")
        else:
            add("❌", "Shadow model: options-implied volatility is no better than the live model.")

    # 7 variants
    var = res.get("variants")
    if var is not None and not var.empty:
        v2 = var[~var["Variant"].isin(["Kalshi price", "Live model, as saved", "Live model, rebuilt"])]
        v2 = v2[v2["Better than live model?"] != "Not enough data yet"]
        yes = v2[(v2["Better than live model?"] == "Yes, clearly") & v2["Profit if traded"].astype(str).str.startswith("Made")]
        if len(yes):
            found.append("variant " + ", ".join(yes["Variant"]) + " is better and profitable")
            add("✅", "Variants: " + ", ".join(yes["Variant"]) + " beat the live model and made money.")
        elif len(v2):
            add("❌", f"Variants: none of the {len(v2)} tried is better than the live model.")

    # 8 sudden edges
    pat = res.get("pattern")
    if pat is not None and not pat.empty and int(pat["Trades"].sum()) > 0:
        enough = pat[pat["Trades"] >= PATTERN_MIN_TRADES]
        if len(enough) and (pd.to_numeric(enough["Return on money risked"], errors="coerce") > 0.02).any():
            ok = enough[pd.to_numeric(enough["Return on money risked"], errors="coerce") > 0.02]["Kind of edge"]
            found.append("these entries made money: " + ", ".join(ok))
            add("✅", "Edge timing: profitable group: " + ", ".join(ok) + ".")
        else:
            add("❌", "Edge timing: sudden, slow and held edges all lose; no entry timing fixes it.")

    # 9 fees and Kalshi bias
    bias = res.get("bias") or {}
    hits = [(w, r["Price paid"]) for w, tb in bias.items() if tb is not None and not tb.empty
            for _, r in tb.iterrows() if str(r["Plain English"]).startswith("Possible edge")]
    if hits:
        found.append("buying the favourite looks profitable at " + ", ".join(sorted({f'{p} ({w})' for w, p in hits})))
        add("✅", "Kalshi's price: buying the favourite looks profitable at " + ", ".join(sorted({f'{p} ({w})' for w, p in hits})) + ". Confirm on newer markets.")
    elif bias:
        add("❌", "Kalshi's price: no price range shows a bias big enough to beat fees.")
    if cost:
        add("ℹ️", f"Fees so far: ${cost['fees']:.2f} on your real trades, against a result of {cost['pnl']:+.2f}.")

    ft = res.get("flow")
    if ft is not None and not ft.empty:
        hit = ft[ft["Plain English"].astype(str).str.startswith("Possible edge")]
        if len(hit):
            found.append("order-flow rule " + ", ".join(hit["Rule"]))
            add("✅", "Order flow: " + ", ".join(hit["Rule"]) + " looks profitable. Confirm on newer markets.")
        elif int(ft["Trades"].max()) < FLOW_MIN_TRADES:
            add("⏳", f"Order flow: collecting ({int(ft['Trades'].max())} of {FLOW_MIN_TRADES} trades on the busiest rule).")
        else:
            add("❌", "Order flow: none of the four rules shows an edge.")

    fw = res.get("favwatch")
    if fw is not None:
        if fw["status"].startswith("PASSED"):
            found.append("the 90%+ favourite watch passed")
            add("✅", f"Favourite watch: passed ({fw['n']} contracts, t {fw['t']:+.2f}).")
        elif fw["n"] < FAV_CONTRACTS:
            add("⏳", f"Favourite watch (90%+ favourites, 3-9 min left): {fw['n']} of {FAV_CONTRACTS} contracts so far.")
        else:
            add("❌", "Favourite watch (90%+ favourites, 3-9 min left): did not pass.")

    # DOGE watch
    w = res.get("watch")
    if w is not None:
        if w["status"].startswith("PASSED"):
            found.append(f"{WATCH_COIN} passed its pre-set test")
            add("✅", f"{WATCH_COIN} watch: passed ({w['n']} trades, t {w['t']:+.2f}).")
        elif w["n"] < WATCH_TRADES:
            add("⏳", f"{WATCH_COIN} watch: {w['n']} of {WATCH_TRADES} trades so far.")
        else:
            add("❌", f"{WATCH_COIN} watch: did not pass.")

    if found:
        return ("mixed", "Something is worth a closer look: " + "; ".join(found)
                + ". It is one result out of many tests, so luck is likely until it repeats on markets "
                  "recorded after today. Don't change anything yet.", lines)
    if waiting >= 2:
        return ("info", "Not enough data yet to say. Check back after more markets are scored.", lines)
    return ("bad", "No test shows an edge. Expect fees and spread to cost money on every trade; "
                   "trading smaller limits the loss, and nothing here supports raising your size.", lines)


def render_model_verdict(saved_settings):
    """The plain-English answer to 'does my model have an edge?' for every coin."""
    st.caption(
        "Uses every market the worker watched and saved the result for, whether or not the "
        "bot traded it. Nothing here is a real or paper trade."
    )
    on = st.toggle("Run the verdict", value=False, key="verdict_on")
    if not on:
        return
    checkpoint = st.session_state.get("verdict_checkpoint", 5)    # sliders sit where they are used
    checkpoint2 = st.session_state.get("verdict_checkpoint2", 5)
    s = normalize_settings(saved_settings)
    keys = ("model_weight", "edge_mid", "edge_drop", "edge_floor", "max_price", "min_prob",
            "min_minutes_left", "max_spread", "live_cross", "basis_mult", "fat_tails")
    res = compute_model_verdicts(json.dumps({k: s[k] for k in keys}), checkpoint, checkpoint2)
    if res.get("error") or not res.get("coins"):
        st.info("No saved market outcomes yet. They start filling in once the worker has "
                "run with the market_results table in place. Check back later.")
        return
    st.caption(f"{res['stored']:,} market outcomes saved. Uses your SAVED settings "
               f"(model weight {s['model_weight']:.0%}).")

    st.markdown("**1. Does the model beat Kalshi's price? (by coin)**")
    st.select_slider("Compare at (minutes left)", options=[3, 5, 8, 10], value=5,
                     key="verdict_checkpoint",
                     help="Which moment in each market the model and Kalshi's price are scored at. "
                          "Also used by the suggested changes.")
    rows = []
    for v in res["coins"]:
        n = v.get("markets", 0)
        rows.append({
            "Coin": v["coin"], "Markets": n,
            "Brier model": round(v["brier_model"], 4) if n else None,
            "Brier Kalshi": round(v["brier_market"], 4) if n else None,
            "Brier blend": round(v["brier_blend"], 4) if n else None,
            "t-stat (model)": round(v["t_model"], 2) if v.get("t_model") is not None else None,
            "When model was 70%+ sure: said": (f"{v['sure_said']:.0%}" if "sure_said" in v else "—"),
            "…it won": (f"{v['sure_won']:.0%} (n={v['sure_n']})" if "sure_won" in v else "—"),
            "Verdict": _verdict_text(v),
        })
    show_df_logos(pd.DataFrame(rows))
    st.caption("Brier: lower is better. The model only adds value if its Brier is clearly below Kalshi's (t-stat above 2.5).")

    st.markdown("**2. What your saved settings would have made on every recorded market (by coin)**")
    sim = res["sim"]
    if sim.empty:
        st.caption("No scored markets yet.")
    else:
        shown = sim.copy()
        for col in ("Win rate", "Model said", "Return on money risked"):
            shown[col] = shown[col].apply(lambda v: f"{v:.1%}" if v is not None and v == v else "—")
        for col in ("Avg P/L per contract", "Total P/L (1 contract each)"):
            shown[col] = shown[col].apply(lambda v: f"{v:+.3f}" if v is not None and v == v else "—")
        shown["t-stat"] = shown["t-stat"].apply(lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
        show_df_logos(shown)
        w = res.get("watch")
        if w is not None:
            st.markdown(
                f"**{WATCH_COIN} watch** (needs {WATCH_TRADES}+ trades and t of {WATCH_T:.0f}+, counted from Sun 7:25 AM): "
                f"{w['n']} trades so far"
                + (f", {w['win']:.0%} won, {w['pnl']:+.2f} ({w['roi']:+.1%} on money risked)"
                   + (f", t {w['t']:+.2f}" if w["t"] is not None else "") if w["n"] else "")
                + f". Status: {w['status']}")
        st.caption("1 contract per trade, fees included. A guide, not a promise.")

    st.select_slider("Shadow model and Variants tabs: compare at (minutes left)", options=[3, 5, 8, 10],
                     value=5, key="verdict_checkpoint2",
                     help="Which moment in each market the Shadow model and Variants tabs score at.")
    _tabs = st.tabs(["Calibration", "Early vs late", "Shadow model", "Variants", "Sudden edges", "Fees & bias", "Order flow", "What if settings"])
    with _tabs[0]:
        curve = res["curve"]
        if curve is None or curve.empty:
            st.caption("Not enough scored markets yet.")
        else:
            diag = pd.DataFrame({"said": [0.5, 1.0], "won": [0.5, 1.0]})
            lines = alt.Chart(curve).mark_line(point=True).encode(
                x=alt.X("said:Q", title="Probability given to the favourite", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0.5, 1.0])),
                y=alt.Y("won:Q", title="How often it actually won", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0.4, 1.0])),
                color=alt.Color("who:N", title=None,
                                scale=alt.Scale(domain=["Model", "Kalshi price"], range=["#d1495b", "#2b6cb0"])),
                tooltip=["who", "bucket", alt.Tooltip("said:Q", format=".1%"),
                         alt.Tooltip("won:Q", format=".1%"), "n"],
            )
            ref = alt.Chart(diag).mark_line(strokeDash=[5, 4], color="#888").encode(x="said:Q", y="won:Q")
            show_chart((ref + lines).properties(height=280))
            st.caption("On the dashed line = probabilities can be taken at face value. Below it = overconfident.")



    with _tabs[1]:
        timing = res.get("timing")
        if timing is None or timing.empty:
            st.caption("Appears once markets are scored.")
        else:
            shown = timing.copy()
            for col in ("Brier model", "Brier Kalshi"):
                shown[col] = shown[col].apply(lambda v: f"{v:.4f}" if v is not None and v == v else "—")
            shown["t-stat (model)"] = shown["t-stat (model)"].apply(
                lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
            for col in ("Win rate", "Return on money risked"):
                shown[col] = shown[col].apply(lambda v: f"{v:.1%}" if v is not None and v == v else "—")
            show_df(shown)
            st.caption("All coins together. The model only helps where its Brier is clearly below Kalshi's (t above 2.5).")

    with _tabs[2]:
        shadow = res.get("shadow")
        if shadow is None or shadow.empty:
            if not res.get("shadow_columns"):
                st.info("The shadow model is not being recorded yet. Run this once in Supabase "
                        "(SQL editor), then update the worker:")
                st.code("alter table prediction_signals add column if not exists shadow_prob "
                        "double precision, add column if not exists shadow_iv double precision;",
                        language="sql")
            else:
                st.caption("Waiting for the worker to record shadow readings. If this stays empty "
                           "for an hour, check that the VM can reach www.deribit.com.")
        else:
            shown = shadow.copy()
            for col in ("Brier live model", "Brier shadow", "Brier Kalshi"):
                shown[col] = shown[col].apply(lambda v: f"{v:.4f}" if v is not None and v == v else "—")
            for col in ("Shadow vs live (t)", "Shadow vs Kalshi (t)"):
                shown[col] = shown[col].apply(lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
            if "Coin" in shown.columns:
                logos = shown["Coin"].isin(COIN_ICONS.keys()).all()
                (show_df_logos if logos else show_df)(shown)
            st.caption("Same model, but volatility comes from options prices. It never trades. Positive t = closer to the real outcome.")

    with _tabs[3]:
        variants, repl = res.get("variants"), res.get("replication")
        if variants is None or variants.empty:
            if not res.get("realized_columns"):
                st.info("Variants need one more column. Run this once in Supabase, then restart the "
                        "worker:")
                st.code("alter table prediction_signals add column if not exists realized_vol "
                        "double precision;", language="sql")
                st.code("notify pgrst, 'reload schema';", language="sql")
            elif isinstance(repl, str):
                st.warning("The variants could not be computed: " + repl)
            else:
                st.caption("Waiting for finished markets that have the saved volatilities.")
        else:
            if not res.get("momentum_columns"):
                st.info("Momentum variants need four more columns. Run this once in Supabase, then "
                        "restart the worker:")
                st.code("alter table prediction_signals add column if not exists spot_chg_30s double "
                        "precision, add column if not exists spot_chg_60s double precision, add column "
                        "if not exists spot_chg_180s double precision, add column if not exists "
                        "btc_chg_60s double precision;", language="sql")
                st.code("notify pgrst, 'reload schema';", language="sql")
            if repl:
                worst = max(r[1] for r in repl)
                if worst > 0.01:
                    st.warning(f"Check failed: rebuilding the live model from the saved inputs misses "
                               f"the probability the worker saved by up to {worst:.3f}. Treat the "
                               "variants below as unreliable until this is explained. Typical gap by "
                               "coin: " + ", ".join(f"{r[0]} {r[1]:.3f} ({r[2]} markets)" for r in repl))
                    with st.expander("Show the rows that miss the most"):
                        st.dataframe(pd.concat([r[3] for r in repl]).sort_values("Gap", ascending=False)
                                     .head(10), hide_index=True)
            for _, r in variants.iterrows():
                if r["Variant"] in ("Kalshi price", "Live model, as saved", "Live model, rebuilt"):
                    continue
                better = r["Better than live model?"]
                if better == "Not enough data yet":
                    continue
                icon = "✅" if better == "Yes, clearly" else ("⚠️" if better.startswith("Slightly") else "❌")
                st.markdown(f"{icon} **{r['Variant']}**: better than the live model? {better}. "
                            f"Would it have made money? {r['Profit if traded']}.")
            shown = variants.copy()
            for col in [c for c in shown.columns if c in ASSETS or c == "Brier (all coins)"]:
                shown[col] = shown[col].apply(lambda v: f"{v:.4f}" if v is not None and v == v else "—")
            for col in ("vs live model (t)", "vs Kalshi (t)"):
                shown[col] = shown[col].apply(lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
            show_df(shown)
            st.caption("Brier: lower is better. Look for t of 3 or more, then confirm on newer markets.")

    with _tabs[4]:
        pat = res.get("pattern")
        if pat is None or pat.empty or int(pat["Trades"].sum()) == 0:
            st.caption("Needs finished markets with readings about a minute apart.")
        else:
            for _, r in pat.iterrows():
                if r["Plain English"]:
                    st.markdown(f"**{r['Kind of edge']}:** {r['Plain English']}")
            shown = pat.drop(columns=["Plain English"]).copy()
            for col in ("Model said (win chance)", "Actually won"):
                shown[col] = shown[col].apply(lambda v: f"{v:.0%}" if v is not None and v == v else "—")
            shown["Return on money risked"] = shown["Return on money risked"].apply(
                lambda v: f"{v:+.1%}" if v is not None and v == v else "—")
            show_df(shown)
            st.caption("Waiting a minute for the edge to hold is only worth it if held edges win about as often as the model says.")

    with _tabs[5]:
        cs = _cost_summary(st.session_state.get("paper_trades"))
        if cs:
            st.markdown(
                f"**Your real trades:** {cs['trades']} settled trades ({cs['contracts']} contracts) paid "
                f"**${cs['fees']:.2f} in fees**. After fees your result is **{cs['pnl']:+.2f}**; before "
                f"fees it would have been **{cs['before_fees']:+.2f}**. "
                + ("Fees are most of the loss." if cs["pnl"] < 0 and cs["fees"] > 0.5 * abs(cs["pnl"])
                   else ""))
        fw = res.get("favwatch")
        if fw is not None:
            st.markdown(
                f"**Favourite watch** (written down Sun 8:00 AM Chicago: buy favourites priced 90%+ with 3-9 "
                f"minutes left; needs {FAV_CONTRACTS}+ contracts and t of {FAV_T:.0f}+ on markets recorded "
                f"after that): {fw['n']} contracts so far"
                + (f", {fw['win']:.1%} won (break-even {fw['break_even']:.1%}), {fw['pnl']:+.2f} "
                   f"({fw['roi']:+.1%})" + (f", t {fw['t']:+.2f}" if fw["t"] is not None else "") if fw["n"] else "")
                + f". Status: {fw['status']}")
        bias = res.get("bias") or {}
        if bias:
            pick = st.selectbox("Buy the favourite when this much time is left", list(bias.keys()),
                                index=3, key="bias_window")
            tbl = bias.get(pick)
            if tbl is None or tbl.empty or int(tbl["Trades"].sum()) == 0:
                st.caption("Needs finished markets with readings in that part of the 15 minutes.")
            else:
                for _, r in tbl.iterrows():
                    if r["Trades"]:
                        st.markdown(f"**Paying {r['Price paid']}:** {r['Plain English']}")
                shown = tbl.drop(columns=["Plain English"]).copy()
                for col in ("Avg price", "Won", "Needed to break even"):
                    shown[col] = shown[col].apply(lambda v: f"{v:.1%}" if v is not None and v == v else "—")
                shown["Profit per contract"] = shown["Profit per contract"].apply(
                    lambda v: f"{v:+.3f}" if v is not None and v == v else "—")
                shown["Return on money risked"] = shown["Return on money risked"].apply(
                    lambda v: f"{v:+.1%}" if v is not None and v == v else "—")
                shown["t-stat"] = shown["t-stat"].apply(
                    lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
                show_df(shown)
                st.caption("No model: buys the favourite at its ask and holds. Six prices x five windows = 30 tests, so only trust t of 3 or more, confirmed on newer markets.")

    with _tabs[6]:
        ft = res.get("flow")
        if ft is None:
            st.info("Order flow is not being recorded yet. Run this once in Supabase, then update "
                    "and restart the worker:")
            st.code("alter table prediction_signals add column if not exists book_imb double "
                    "precision, add column if not exists book_depth double precision, add column "
                    "if not exists flow_60s double precision, add column if not exists flow_180s "
                    "double precision, add column if not exists trade_vol_180s double precision;",
                    language="sql")
            st.code("notify pgrst, 'reload schema';", language="sql")
        else:
            for _, r in ft.iterrows():
                st.markdown(f"**{r['Rule']}:** {r['Plain English']}")
            shown = ft.drop(columns=["Plain English"]).copy()
            for col in ("Won", "Needed to break even"):
                shown[col] = shown[col].apply(lambda v: f"{v:.1%}" if v is not None and v == v else "—")
            shown["Return on money risked"] = shown["Return on money risked"].apply(
                lambda v: f"{v:+.1%}" if v is not None and v == v else "—")
            shown["t-stat"] = shown["t-stat"].apply(lambda v: f"{v:+.2f}" if v is not None and v == v else "—")
            show_df(shown)
            st.caption("Strong flow = top quarter of that coin's net taker flow over 3 minutes, or "
                       "book imbalance beyond 0.5. Four rules fixed in advance; trust only t of 3+ on "
                       f"{FLOW_MIN_TRADES}+ trades, confirmed on newer markets.")

    with _tabs[7]:
        any_whatif = False
        for key, title in (("whatif_edge", "If the edge bar were different"),
                           ("whatif_price", "If the highest price were different")):
            tbl = res.get(key)
            if tbl is not None and not tbl.empty:
                any_whatif = True
                st.markdown(f"**{title}**")
                shown = tbl.drop(columns=[c for c in tbl.columns if c.startswith("_")]).copy()
                for col in ("Win rate", "Return on money risked"):
                    shown[col] = shown[col].apply(
                        lambda v: f"{v:.1%}" if v is not None and v == v else "—")
                show_df(shown)
        if any_whatif:
            st.caption("Your saved settings replayed on past markets with only this one setting changed. "
                       "1 contract per trade, fees included.")
        else:
            st.caption("Appears once enough markets are scored.")

    st.divider()
    st.markdown("### Recommendation")
    kind, headline, notes = _recommendation(res, cs)
    {"good": st.success, "bad": st.error, "mixed": st.warning}.get(kind, st.info)(headline)
    for label, icons in (("Worth a closer look", ("✅", "⚠️")), ("Still collecting data", ("⏳",)),
                         ("No edge found", ("❌",)), ("For reference", ("ℹ️",))):
        group = [(i, x) for i, x in notes if i in icons]
        if group:
            st.markdown(f"**{label}**")
            for icon, text in group:
                st.markdown(f"{icon} {text}")

# ---------------------------- Session state ---------------------------------
if "paper_trades" not in st.session_state:
    st.session_state.paper_trades = load_trades()
if "seen_markets" not in st.session_state:
    st.session_state.seen_markets = {
        trade.get("ticker") for trade in st.session_state.paper_trades
    }
if "starting_bankroll" not in st.session_state:
    st.session_state.starting_bankroll = float(SAVED["paper_bankroll"])
if "outcomes" not in st.session_state:
    st.session_state.outcomes = {}
if "calib_attempts" not in st.session_state:
    st.session_state.calib_attempts = {}
if "last_logged" not in st.session_state:
    st.session_state.last_logged = {}
if "trade_events" not in st.session_state:
    st.session_state.trade_events = []
    for saved_trade in st.session_state.paper_trades:
        add_event(saved_trade, "OPENED")
        if saved_trade.get("status") in ("WON", "LOST"):
            add_event(saved_trade, "CLOSED", saved_trade.get("result", "—"))


# ---------------------------- Sidebar ----------------------------------------
with st.sidebar:
    st.header("Connections")
    if supabase_connected:
        st.success("Supabase connected")
    else:
        st.error("Supabase connection failed")
        if supabase_error:
            st.code(supabase_error[:500])

    auth_result = {
        "ok": False,
        "message": "Not checked",
        "balance": None,
        "balance_raw": None,
    }
    try:
        auth_result = kalshi_auth_status_resilient()
        if auth_result["ok"]:
            st.success(auth_result["message"])
            if auth_result.get("balance") is not None:
                st.metric("Kalshi live balance", auth_result["balance"])
        else:
            st.warning(auth_result["message"])
    except Exception:
        st.warning("Could not check Kalshi credentials.")

    st.divider()
    st.header("Trading mode")
    # A new session (e.g. your phone) starts from what the worker is really
    # running. If no worker is online it starts OFF, so a browser tab can never
    # begin trading real money by itself.
    live_mode = st.toggle(
        "🔴 LIVE TRADING",
        value=bool(SAVED["live_mode"]) and worker_alive,
        help="OFF = paper only. ON = real money on Kalshi.",
    )
    if live_mode:
        st.error("LIVE MODE — real capital at risk")
        live_coins = st.multiselect(
            "Coins that may trade live",
            options=list(ASSETS),
            default=[c for c in SAVED["live_coins"] if c in ASSETS],
            help="Only these coins can place real orders. The rest stay paper-only. "
                 "The daily loss limit and the open-position cap are shared by all coins.",
        )
        max_contracts_live = st.number_input(
            "Hard max contracts per live order",
            min_value=1,
            max_value=25,
            value=int(SAVED["max_contracts_live"]),
            help="The most contracts in one live order. The risk budget (a % of your Kalshi "
                 "cash, set below) can still make an order smaller.",
            step=1,
        )
        live_tif = st.selectbox(
            "Live time-in-force",
            options=["immediate_or_cancel", "fill_or_kill", "good_till_canceled"],
            index=["immediate_or_cancel", "fill_or_kill", "good_till_canceled"].index(
                SAVED["live_tif"]
            ),
            help="IOC recommended. Orderbook size is checked before sending.",
        )
        allow_one_cent_cross = st.checkbox(
            "Allow +1¢ cross for IOC fills",
            value=bool(SAVED["live_cross"]),
            help="Improves fill rate. Edge is re-checked after the cross.",
        )
        slippage = 0.01 if allow_one_cent_cross else 0.0
    else:
        max_contracts_live = 999
        live_tif = "immediate_or_cancel"
        paper_slip_cents = st.slider(
            "Paper slippage (¢ above best ask)",
            min_value=0,
            max_value=3,
            value=int(round(SAVED["paper_slippage"] * 100)),
            help="Paper fills use the live orderbook plus this slippage.",
        )
        slippage = paper_slip_cents / 100.0
        st.info("Paper mode — no real orders")

    st.divider()
    st.header("Model & filters")
    model_weight_pct = st.slider(
        "Weight on model vs market midpoint",
        min_value=0,
        max_value=100,
        value=int(round(SAVED["model_weight"] * 10) * 10),
        step=10,
        format="%d%%",
        help=(
            "Final probability = w × model + (1 − w) × Kalshi midpoint. "
            "Lower = more skeptical of the model. 0% never finds edge by design."
        ),
    )
    model_weight = model_weight_pct / 100.0
    min_minutes_left = st.slider(
        "Don't enter with less than (minutes)", min_value=1, max_value=8,
        value=int(SAVED["min_minutes_left"])
    )
    max_spread_cents = st.slider(
        "Max bid/ask spread (¢)", min_value=2, max_value=15,
        value=int(round(SAVED["max_spread"] * 100))
    )
    max_spread = max_spread_cents / 100.0

    st.divider()
    st.header("Risk controls")
    risk_pct = st.slider(
        "Risk budget per trade",
        min_value=1,
        max_value=5,
        value=int(SAVED["risk_pct"]),
        format="%d%%",
        help="Live: % of Kalshi cash. Paper: % of paper bankroll.",
    )
    st.markdown("**Minimum edge to trade (sliding scale)**")
    st.caption("The edge needed depends on the price paid: cheap contracts need a lot, "
               "expensive ones very little. Applies to paper and live.")
    edge_mid_pct = st.slider(
        "Edge needed at a 50¢ contract", min_value=0.5, max_value=10.0, step=0.25,
        value=float(round(float(SAVED.get("edge_mid", 0.025)) * 100 * 4) / 4), format="%.2f%%",
        help="The anchor of the curve: a coin-flip priced contract needs this much edge.",
    )
    edge_drop = st.slider(
        "How fast the need shrinks as price rises", min_value=1.5, max_value=10.0, step=0.5,
        value=float(round(float(SAVED.get("edge_drop", 5.0)) * 2) / 2), format="%.1f×",
        help="Every 20¢ of price divides the edge needed by this. At 5×: 2.5% at 50¢, "
             "0.5% at 70¢, 0.1% at 90¢. Higher = the bar falls faster.",
    )
    edge_floor_pct = st.slider(
        "Lowest edge ever accepted", min_value=0.0, max_value=3.0, step=0.05,
        value=float(round(float(SAVED.get("edge_floor", 0.001)) * 100 * 20) / 20),
        format="%.2f%%",
    )
    _prices = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    _need = [required_edge(edge_mid_pct / 100.0, edge_drop, edge_floor_pct / 100.0, p)
             for p in _prices]
    st.markdown(
        "| Price paid | " + " | ".join(f"{int(p * 100)}¢" for p in _prices) + " |\n"
        "|---|" + "---|" * len(_prices) + "\n"
        "| **Edge needed** | " + " | ".join(f"{n * 100:.2f}%" for n in _need) + " |"
    )
    st.caption(
        f"At a coin-flip price (50¢) you need {_need[2] * 100:.2f}%, at 70¢ "
        f"{_need[4] * 100:.2f}%, at 90¢ {_need[6] * 100:.2f}%. Cheap contracts are "
        "capped at 10%."
    )
    min_prob_pct = st.slider(
        "Minimum win probability to enter a trade",
        min_value=0,
        max_value=80,
        value=int(round(float(SAVED.get("min_prob", 0.0)) * 100)),
        step=5,
        format="%d%%",
        help="Skip any trade where the blended probability of the side you'd buy "
             "winning is below this. 0% = off. Cheap longshots have low probability, "
             "so raising this filters them out.",
    )
    max_price_pct = st.slider(
        "Highest price to pay per contract",
        min_value=80,
        max_value=99,
        value=int(round(float(SAVED.get("max_price", 0.96)) * 100)),
        step=1,
        format="%d¢",
        help="Never buy a contract that costs more than this (including the 1¢ cross). "
             "Above about 96¢ you risk nearly a dollar to win a few cents, and one loss "
             "wipes out many wins. 99¢ = no cap.",
    )
    st.markdown("**Self-calibration**")
    autocal_on = st.checkbox(
        "Let the bot correct its own overconfidence",
        value=bool(SAVED.get("autocal_enabled", False)),
        help="The bot checks every settled trade: when it said 70-80%, how often did it win? If "
             "it has been overconfident in a range, it takes a few points off there before "
             "working out the edge (never more than 6 points). It only adjusts a range after "
             "10 trades there. The 'Self-calibration' section on the dashboard shows what it "
             "learned and what changed. Click Save after changing this.",
    )
    fat_on = st.checkbox(
        "Experimental: fatter-tailed probability curve",
        value=bool(SAVED.get("fat_tails", False)),
        help="Uses a curve where huge moves are more likely. Side effect: it is MORE confident "
             "at moderate distances from the strike and less confident only far away, so on "
             "its own it does not fix overconfidence. Off by default.",
    )
    st.markdown("**Late high-confidence rule**")
    late_on = st.checkbox(
        "Buy a very likely side near expiry, regardless of edge",
        value=bool(SAVED.get("late_enabled", False)),
        help="When ON, inside the window below the bot buys any side whose win probability "
             "is at least your threshold, even if the edge check would say no. It still "
             "respects the highest price, spread limit, open-position limit and daily loss "
             "limit. Warning: the probability is mostly the market's own price, so this can "
             "buy at a price that leaves no edge.",
    )
    late_minutes = st.slider(
        "Late rule window: minutes left",
        min_value=1, max_value=8,
        value=int(round(float(SAVED.get("late_minutes", 5.0)))),
        step=1, format="%d min", disabled=not late_on,
    )
    late_prob_pct = st.slider(
        "Late rule: win probability needed",
        min_value=85, max_value=99,
        value=int(round(float(SAVED.get("late_prob", 0.90)) * 100)),
        step=1, format="%d%%", disabled=not late_on,
    )
    late_require_profit = st.checkbox(
        "Late rule: skip trades that can't make money after fees",
        value=bool(SAVED.get("late_require_profit", False)),
        help="When ON, the late rule only buys when the model's win chance is higher than the "
             "price plus fees (positive expected profit on the real order). When OFF, it buys "
             "whenever the probability bar is met, even at a price that leaves no margin.",
        disabled=not late_on,
    )
    with st.expander("Advanced: model uncertainty per coin"):
        st.caption(
            "Kalshi settles on a benchmark price that differs slightly from the exchange "
            "prices this bot watches. This multiplier sets how much extra room the model "
            "leaves for that gap (1.0 = the BTC baseline, about 1.5 basis points). Higher = "
            "less confident near expiry, so fewer and more cautious trades. The defaults for "
            "ETH, XRP, SOL and DOGE are estimates, not measurements."
        )
        _saved_basis = SAVED.get("basis_mult") or {}
        basis_mult = {}
        for _coin, _cfg in ASSETS.items():
            basis_mult[_coin] = st.slider(
                f"{_coin} uncertainty ×", min_value=0.5, max_value=8.0, step=0.5,
                value=float(_saved_basis.get(_coin, _cfg["basis_mult"])),
                format="%.1f×", key=f"basis_{_coin}",
            )
    max_open = st.selectbox(
        "Maximum simultaneous positions (active mode)",
        [1, 2, 3, 4, 5],
        index=[1, 2, 3, 4, 5].index(int(SAVED["max_open"])),
        help="Counts only positions in the mode you are currently running.",
    )

    if not live_mode:
        bankroll = st.number_input(
            "Paper starting bankroll ($)",
            min_value=50.0,
            max_value=5000.0,
            value=float(st.session_state.starting_bankroll),
            step=10.0,
            help="Simulated capital for paper trades only. Ignored when LIVE is on.",
        )
    else:
        bankroll = float(st.session_state.starting_bankroll)
        st.caption(
            "Paper bankroll is ignored in live mode. "
            "Sizing uses your real Kalshi balance."
        )

    st.divider()
    st.header("Kill switch (live only)")
    daily_loss_limit = st.number_input(
        "Daily live loss limit ($)",
        min_value=5.0,
        max_value=200.0,
        value=float(SAVED["daily_loss_limit"]),
        step=5.0,
        help="Uses LIVE settled P/L only (Chicago day, midnight to midnight). Paper results are ignored.",
    )

    st.divider()
    st.header("Crypto shard auto-fill")
    shard_autofill = st.checkbox(
        "Top up the crypto shard automatically",
        value=bool(SAVED.get("shard_autofill", False)),
        help="Kalshi keeps cash per shard and crypto orders can only spend what sits on "
             "Exchange 2. When it runs low, the worker moves money from Exchange 0 "
             "(inside your own account; nothing leaves Kalshi).",
    )
    shard_topup = st.number_input(
        "Dollars per top-up", min_value=5.0, max_value=25.0,
        value=float(SAVED.get("shard_topup", 25.0)), step=5.0, disabled=not shard_autofill)
    shard_low = st.number_input(
        "Top up when crypto cash is below ($)", min_value=2.0, max_value=100.0,
        value=float(SAVED.get("shard_low", 10.0)), step=1.0, disabled=not shard_autofill)
    shard_daily_cap = st.number_input(
        "Most to move per day ($)", min_value=0.0, max_value=500.0,
        value=float(SAVED.get("shard_daily_cap", 100.0)), step=25.0, disabled=not shard_autofill,
        help="A hard stop. Once reached, no more top-ups until the next Chicago day (midnight).")
    _xfers = load_bot_state("shard_transfers")
    if isinstance(_xfers, dict) and _xfers.get("log"):
        _last = _xfers["log"][-1]
        st.caption(
            f"Last top-up: ${float(_last.get('amount', 0)):.2f} "
            f"({'ok' if _last.get('ok') else 'FAILED'}) · moved today: "
            f"${float(_xfers.get('total', 0)):.2f}")

    st.caption(
        "Paper and live are tracked separately. "
        "Kill-switch and open-position limits apply per mode."
    )

    st.divider()
    st.header("Always-on worker")
    if worker_alive:
        st.success(
            f"Online · last beat {int(worker_age)}s ago · {heartbeat.get('scans', '?')} scans"
        )
        st.caption(
            f"Worker state: {heartbeat.get('state', '?')} (mode {heartbeat.get('mode', '?')}). "
            "While it is online this dashboard only displays: it does not trade, "
            "log signals or settle trades."
        )
        if heartbeat.get("last_error"):
            st.warning(f"Worker's last error: {heartbeat['last_error']}")
    elif heartbeat:
        st.warning(
            f"Worker offline (last beat {to_local(_hb_time)} Chicago). "
            "This dashboard trades and logs by itself while a tab is open."
        )
    else:
        st.caption("No worker has reported in yet. See SETUP.md to run worker.py on a free VM.")
    worker_enabled = st.checkbox(
        "Allow worker to enter new trades",
        value=bool(SAVED["enabled"]),
        help="Untick to pause entries. The worker keeps logging signals and settling trades.",
    )
    confirm_live = True
    if live_mode:
        confirm_live = st.checkbox(
            "I understand saving this lets the worker place REAL orders", value=False
        )
    if st.button("💾 Save these settings for the worker", disabled=not confirm_live):
        new_settings = {
            "enabled": bool(worker_enabled),
            "live_mode": bool(live_mode),
            "live_coins": list(live_coins) if live_mode else SAVED["live_coins"],
            "model_weight": model_weight,
            "min_minutes_left": int(min_minutes_left),
            "max_spread": max_spread,
            "risk_pct": int(risk_pct),
            "min_prob": min_prob_pct / 100.0,
            "max_price": max_price_pct / 100.0,
            "autocal_enabled": bool(autocal_on),
            "fat_tails": bool(fat_on),
            "late_enabled": bool(late_on),
            "late_minutes": float(late_minutes),
            "late_prob": late_prob_pct / 100.0,
            "late_require_profit": bool(late_require_profit),
            "edge_mid": edge_mid_pct / 100.0,
            "edge_drop": float(edge_drop),
            "edge_floor": edge_floor_pct / 100.0,
            "basis_mult": {k: float(v) for k, v in basis_mult.items()},
            "max_open": int(max_open),
            "paper_bankroll": float(bankroll),
            "paper_slippage": SAVED["paper_slippage"] if live_mode else slippage,
            "max_contracts_live": int(max_contracts_live) if live_mode else SAVED["max_contracts_live"],
            "live_tif": live_tif if live_mode else SAVED["live_tif"],
            "live_cross": (slippage > 0) if live_mode else SAVED["live_cross"],
            "daily_loss_limit": float(daily_loss_limit),
            "shard_autofill": bool(shard_autofill),
            "shard_topup": float(shard_topup),
            "shard_low": float(shard_low),
            "shard_daily_cap": float(shard_daily_cap),
        }
        had_saved = isinstance(load_bot_state("settings"), dict)
        changes = settings_changes(SAVED, normalize_settings(new_settings)) if had_saved else []
        saved_ok = save_bot_state("settings", new_settings)
        if saved_ok:
            load_saved_settings.clear()
            st.success("Saved. The worker applies it on its next scan.")
            try:  # the change log must never get in the way of saving
                if changes or not had_saved:
                    prior = load_bot_state("settings_log")
                    entries = list((prior or {}).get("entries") or [])
                    entries.append({
                        "at": datetime.now(timezone.utc).isoformat(),
                        "changes": changes or [{"setting": "First save", "from": "—", "to": "settings stored"}],
                    })
                    save_bot_state("settings_log", {"entries": entries[-300:]})
                    load_settings_log.clear()
            except Exception:
                pass

st.session_state.starting_bankroll = float(bankroll)


# ---------------------------- Main scan --------------------------------------
try:
    st.session_state.pop("price_feed_note", None)
    btc, venues, closes, returns = get_market_data()
    if st.session_state.get("price_feed_note"):
        st.caption(st.session_state["price_feed_note"])
    markets = get_kalshi_markets()
    now = datetime.now(timezone.utc)
    if worker_alive:
        # The worker owns trading: show what it has written to the database.
        st.session_state.paper_trades = load_trades_cached()
        st.session_state.trade_events = []
        for _t in st.session_state.paper_trades:
            add_event(_t, "OPENED")
            if _t.get("status") in ("WON", "LOST"):
                add_event(_t, "CLOSED", "—")
    else:
        settle_open_trades()

    open_markets = []
    for market in markets:
        close_dt = parse_time(market.get("close_time") or market.get("expiration_time"))
        if close_dt and close_dt > now:
            market["_close_dt"] = close_dt
            open_markets.append(market)
    open_markets.sort(key=lambda item: item["_close_dt"])
    open_tickers = {str(m.get("ticker")) for m in open_markets}

    all_trades = st.session_state.paper_trades
    _all_paper = trades_by_mode(all_trades, "PAPER")
    # The portfolio views below track BTC; the report card covers every coin.
    paper_trades = [t for t in _all_paper if coin_of(t.get("ticker")) in ("BTC", None)]
    live_trades = trades_by_mode(all_trades, "LIVE")

    paper_realized = realized_pnl(paper_trades)
    live_realized = realized_pnl(live_trades)
    paper_open = open_positions_list(paper_trades)
    live_open = open_positions_list(live_trades)
    paper_settled = settled_list(paper_trades)
    live_settled = settled_list(live_trades)
    paper_open_cost = sum(float(t.get("total_cost", 0.0) or 0.0) for t in paper_open)
    live_open_cost = sum(float(t.get("total_cost", 0.0) or 0.0) for t in live_open)
    review_trades = [t for t in all_trades if t.get("status") == "REVIEW"]

    if live_mode:
        active_mode = "LIVE"
        if auth_result.get("ok") and auth_result.get("balance_raw") is not None:
            available = float(auth_result["balance_raw"])
        else:
            available = 0.0
        risk_base = available
        open_count = len(live_open)
    else:
        active_mode = "PAPER"
        available = bankroll + paper_realized - paper_open_cost
        risk_base = bankroll
        open_count = len(paper_open)

    today_live_pnl = todays_realized_pnl(all_trades, mode="LIVE")
    kill_switch_triggered = today_live_pnl <= -abs(daily_loss_limit)

    if review_trades:
        st.warning(
            f"{len(review_trades)} order(s) have an unknown state (REVIEW). "
            "Check Kalshi for the real position, then fix or delete the row in "
            "Supabase. Trade IDs: "
            + ", ".join(str(t.get("trade_id")) for t in review_trades)
        )

    stale_open = [
        t for t in (live_open if live_mode else paper_open)
        if parse_time(t.get("entered_at"))
        and (now - parse_time(t["entered_at"])).total_seconds() > 25 * 60
    ]
    if stale_open:
        st.warning(
            f"{len(stale_open)} {active_mode} position(s) entered over 25 minutes ago "
            "are still OPEN, so they are probably failing to settle and are using up "
            "your open-position limit. Trade IDs: "
            + ", ".join(str(t.get("trade_id")) for t in stale_open)
        )

    top = st.columns(5)
    top[0].metric("Mode", "🔴 LIVE" if live_mode else "🧪 PAPER")
    top[4].metric(
        "Balance" if live_mode else "Paper balance", f"${available:,.2f}",
        help=("Your Kalshi cash across all exchanges, not counting positions that are "
              "still open. Only the crypto exchange (Exchange 2) can be spent by the bot."
              if live_mode else "Simulated cash: starting bankroll plus paper profit, "
              "minus the cost of open paper positions."),
    )
    top[1].metric(
        f"Open orders ({active_mode})", open_count,
        help="Positions entered and not yet settled, across all coins in this mode.",
    )
    top[2].metric(
        "Today LIVE P/L",
        f"${today_live_pnl:+,.2f}",
        delta="KILL SWITCH" if kill_switch_triggered else None,
        delta_color="inverse",
    )
    _acc = trade_report(live_trades)
    if _acc:
        top[3].metric(
            "Live win rate vs model", f"{_acc['actual']:.0%}",
            delta=f"model said {_acc['said']:.0%}", delta_color="off",
            help=f"{_acc['n']} settled live trades. If the win rate is well below what "
                 "the model said, it is overconfident. "
                 + ("Too few trades to judge yet." if _acc["n"] < REPORT_MIN_TRADES else ""),
        )
    else:
        top[3].metric("Live win rate vs model", "—", help="No settled live trades yet.")

    if live_mode and kill_switch_triggered:
        st.error(
            f"🛑 DAILY LIVE LOSS KILL-SWITCH ACTIVE  "
            f"(today live realized P/L: ${today_live_pnl:+,.2f}  ·  limit: −${daily_loss_limit:,.2f}).  "
            "No new live orders until tomorrow (UTC). Paper is unaffected."
        )
    elif live_mode:
        remaining_budget = daily_loss_limit + today_live_pnl
        st.warning(
            f"Live trading active. Risk ≈ {risk_pct}% of Kalshi cash ${risk_base:,.2f} "
            f"(~${risk_base * risk_pct / 100:.2f}). Max {max_contracts_live} contract(s).  "
            f"Daily live loss budget remaining: ${remaining_budget:,.2f}."
        )
    else:
        st.info(
            f"Paper mode — simulated bankroll ${bankroll:,.2f}. "
            "Fills use the live orderbook plus slippage. "
            "Live history is tracked separately below."
        )

    if worker_alive:
        st.success(
            "🟢 Always-on worker is online and handling trades. "
            "This page is a read-only view of what it writes to the database."
        )
    st.caption(
        f"Last scan: {to_local(now, '%I:%M:%S %p')} Chicago · Auto-refresh: 5 seconds · "
        f"Spot venues: {', '.join(venues)}"
    )

    signal_rows = []
    entry_messages = []
    risk_budget = risk_base * min(risk_pct, 5) / 100.0
    _edge_cfg = {"min_edge": 0.03, "edge_mid": edge_mid_pct / 100.0,
                 "edge_drop": float(edge_drop), "edge_floor": edge_floor_pct / 100.0,
                 "max_price": max_price_pct / 100.0}

    def _req_edge(price):
        return effective_min_edge(_edge_cfg, None, bool(live_mode), price)

    for market in open_markets[:50]:
        ticker = str(market.get("ticker") or "")
        title = str(market.get("title") or market.get("subtitle") or "BTC 15-minute market")
        close_dt = market["_close_dt"]
        minutes_left = max(0.01, (close_dt - now).total_seconds() / 60.0)
        strike = num(market.get("floor_strike_dollars"))
        if strike is None:
            strike = num(market.get("floor_strike"))
        yes_ask = dollars(market, "yes_ask")
        no_ask = dollars(market, "no_ask")
        verified = contract_is_verified(market) and strike is not None
        averaged = contract_is_averaged(market)

        # The market-list quote can lag the real book. Price the signal off
        # the orderbook asks you could actually lift, so BUY means executable.
        yes_ask_q, no_ask_q = yes_ask, no_ask
        if verified:
            try:
                book = get_orderbook_cached(ticker)
                book_yes, _ = best_ask_and_size(book, "YES")
                book_no, _ = best_ask_and_size(book, "NO")
                if book_yes is not None:
                    yes_ask = book_yes
                if book_no is not None:
                    no_ask = book_no
            except Exception:
                pass

        mid = spread = None
        if yes_ask is not None and no_ask is not None:
            mid = (yes_ask + (1.0 - no_ask)) / 2.0
            spread = yes_ask + no_ask - 1.0

        p_raw = (
            estimate_yes_probability(
                btc, strike, returns, minutes_left, averaged,
                basis_sigma=BASIS_SIGMA * basis_mult.get("BTC", ASSETS["BTC"]["basis_mult"]))
            if verified
            else None
        )
        p_yes = None
        if p_raw is not None and mid is not None:
            p_yes = model_weight * p_raw + (1.0 - model_weight) * mid
        p_no = 1.0 - p_yes if p_yes is not None else None

        tradable = (
            p_yes is not None
            and spread is not None
            and 0 <= spread <= max_spread
            and minutes_left >= min_minutes_left
        )

        chosen_side = chosen_price = chosen_prob = chosen_edge = None
        best_side = None
        late_pick = False
        if tradable:
            yes_exec = min(yes_ask + slippage, 0.99)
            no_exec = min(no_ask + slippage, 0.99)
            candidates = [
                (p_yes - yes_exec - fee_per_contract(yes_exec), "YES", yes_exec, p_yes),
                (p_no - no_exec - fee_per_contract(no_exec), "NO", no_exec, p_no),
            ]
            chosen_edge, chosen_side, chosen_price, chosen_prob = max(
                candidates, key=lambda item: item[0] - _req_edge(item[2])
            )
            best_side = chosen_side
            if chosen_edge < _req_edge(chosen_price):
                chosen_side = None
            elif chosen_price > max_price_pct / 100.0 + 1e-9:
                chosen_side = None  # above the highest price you're willing to pay
            # late rule: near expiry, take a very likely side whatever its edge
            if chosen_side is None and late_on and minutes_left <= late_minutes:
                sure = [c for c in candidates
                        if c[3] >= late_prob_pct / 100.0
                        and c[2] <= max_price_pct / 100.0 + 1e-9]
                if sure:
                    chosen_edge, chosen_side, chosen_price, chosen_prob = max(
                        sure, key=lambda c: c[3])
                    best_side = chosen_side
                    late_pick = True

        if chosen_side:
            signal_text = f"BUY {chosen_side}"
        elif not verified:
            signal_text = "RULES UNVERIFIED"
        elif p_yes is None:
            signal_text = "NO DATA"
        elif spread is None or spread > max_spread or spread < 0:
            signal_text = "WIDE SPREAD"
        elif minutes_left < min_minutes_left:
            signal_text = "TOO CLOSE TO EXPIRY"
        else:
            signal_text = "NO TRADE"

        signal_rows.append(
            {
                "Market": ticker,
                "Question": title[:58],
                "Strike": strike,
                "Min left": round(minutes_left, 1),
                "YES model": p_raw,
                "Mkt mid": mid,
                "YES blended": p_yes,
                "YES ask": yes_ask,
                "NO ask": no_ask,
                "YES quote": yes_ask_q,
                "NO quote": no_ask_q,
                "Best side": best_side,
                "Best edge": chosen_edge,
                "Signal": signal_text,
            }
        )

        row = signal_rows[-1]

        # Throttled logging. yes_probability is the RAW model output so that
        # calibration can score the model itself.
        if (supabase and not worker_alive
                and time.time() - st.session_state.last_logged.get(ticker, 0) >= LOG_EVERY_SECONDS):
            st.session_state.last_logged[ticker] = time.time()
            db_insert(
                "market_snapshots",
                {
                    "ticker": ticker,
                    "btc_price": btc,
                    "strike": strike,
                    "minutes_left": minutes_left,
                    "yes_ask": yes_ask,
                    "no_ask": no_ask,
                    "market_verified": verified,
                },
            )
            db_insert(
                "prediction_signals",
                {
                    "ticker": ticker,
                    "btc_price": btc,
                    "strike": strike,
                    "minutes_left": minutes_left,
                    "yes_probability": p_raw,
                    "no_probability": (1.0 - p_raw) if p_raw is not None else None,
                    "yes_ask": yes_ask,
                    "no_ask": no_ask,
                    "best_edge": chosen_edge,
                    "signal": signal_text,
                    "chosen_side": chosen_side,
                    "market_verified": verified,
                },
            )

        already_traded_side = any(
            t.get("ticker") == ticker
            and t.get("side") == chosen_side
            and t.get("status") in ("OPEN", "REVIEW")
            and trade_mode(t) == active_mode
            for t in all_trades
        )

        block_reason = ""
        if chosen_side:
            if worker_alive:
                block_reason = "worker is handling trades"
            elif already_traded_side:
                block_reason = "already holding this side"
            elif open_count >= max_open:
                block_reason = f"max open positions ({max_open}) reached"
            elif available <= 0:
                block_reason = "no cash available"
            elif live_mode and kill_switch_triggered:
                block_reason = "kill switch active"
            elif live_mode and not auth_result.get("ok"):
                block_reason = "Kalshi auth failed"

        if chosen_side and not block_reason:
            trade, block_reason = attempt_entry(
                ticker=ticker,
                title=title,
                strike=strike,
                side=chosen_side,
                prob=chosen_prob,
                quote_ask=chosen_price,
                mode=active_mode,
                tif=live_tif,
                risk_budget=risk_budget,
                available=available,
                max_contracts=max_contracts_live if live_mode else None,
                min_edge=-1.0 if late_pick else _req_edge(chosen_price),
                min_prob=min_prob_pct / 100.0,
                max_price=max_price_pct / 100.0,
                slippage=slippage,
                now=now,
            )
            if trade:
                st.session_state.paper_trades.append(trade)
                st.session_state.seen_markets.add(ticker)
                add_event(trade, "OPENED")
                if trade.get("status") == "OPEN":
                    available -= float(trade["total_cost"])
                    open_count += 1
                    mode_tag = "LIVE" if live_mode else "Paper"
                    entry_messages.append(
                        f"{mode_tag} BUY {trade['side']}: {int(trade['contracts'])} of "
                        f"{ticker} at ${trade['entry_price']:.2f} "
                        f"(risk ${trade['total_cost']:.2f})"
                    )
        row["Note"] = block_reason

    # ------------------------ Signals table ----------------------------------
    st.subheader("Live strategy signals")

    def pct(value):
        return f"{value:.1%}" if isinstance(value, (float, int)) else "—"

    # BTC is computed here; the other coins are scanned by the worker, which
    # publishes their latest signals. One table for all of them.
    other_compact, other_detail, other_notes = published_signal_rows(load_other_signals())
    compact_rows = [
        {
            "Coin": "BTC",
            "Signal": r["Signal"],
            "Side": r["Best side"] or "—",
            "Edge": pct(r["Best edge"]),
            "Min left": r["Min left"],
            "Strike": f"${r['Strike']:,.0f}" if r["Strike"] is not None else "—",
            "Model": pct(r["YES model"]),
            "Market": pct(r["Mkt mid"]),
            "Blend": pct(r["YES blended"]),
        }
        for r in signal_rows
    ] + other_compact
    if compact_rows:
        show_df_logos(pd.DataFrame(compact_rows))
        if other_notes:
            st.caption(" · ".join(other_notes))
        st.caption(
            "**Signal** is the decision. **Side/Edge** = the better side to buy and "
            "its edge after fees (needs to clear the sliding-scale bar for its price). "
            "**Model / Market / Blend** = the probability the coin finishes at or above "
            "the strike (YES): your raw model, Kalshi's midpoint, and the mix used "
            "for trading. BTC refreshes every few seconds; the other coins every ~30. "
            "Experimental, not a proven forecast."
        )
        with st.expander("Full details (tickers and asks)"):
            frames = []
            if signal_rows:
                btc_detail = pd.DataFrame(signal_rows)
                for column in ("YES model", "Mkt mid", "YES blended", "YES ask", "NO ask", "YES quote", "NO quote", "Best edge"):
                    btc_detail[column] = btc_detail[column].apply(pct)
                btc_detail["Strike"] = btc_detail["Strike"].apply(
                    lambda value: f"${value:,.2f}" if value is not None else "—"
                )
                btc_detail.insert(0, "Coin", "BTC")
                frames.append(btc_detail)
            if other_detail:
                frames.append(pd.DataFrame(other_detail))
            show_df(pd.concat(frames, ignore_index=True).fillna("—").astype(str))
    else:
        st.info("No active 15-minute markets with a future close time were returned.")

    render_edge_plot(_edge_cfg, bool(live_mode))
    render_edge_log()

    for message in entry_messages:
        st.toast(message, icon="🧪" if not live_mode else "💰")
    if entry_messages:
        st.success(
            "New entr" + ("y" if len(entry_messages) == 1 else "ies") + " recorded."
        )

    # ------------------------ Portfolios (separated) -------------------------
    st.divider()
    st.subheader("Portfolios (paper vs live)")

    col_live, col_paper = st.columns(2)

    with col_live:
        st.markdown("### 🔴 Live (real money)")
        live_avail_display = (
            f"${float(auth_result['balance_raw']):,.2f}"
            if auth_result.get("ok") and auth_result.get("balance_raw") is not None
            else "—"
        )
        c = st.columns(2)
        c[0].metric("Kalshi cash", live_avail_display)
        c[1].metric("Realized P/L", f"${live_realized:+,.2f}")
        c2 = st.columns(2)
        c2[0].metric("Open", len(live_open))
        c2[1].metric("Settled", len(live_settled))
        st.metric("Today live P/L", f"${today_live_pnl:+,.2f}")
        if live_settled:
            live_wins = sum(1 for t in live_settled if float(t.get("pnl", 0) or 0) > 0)
            st.caption(f"Live win rate: {live_wins / len(live_settled):.1%} ({live_wins}/{len(live_settled)})")
        if live_open:
            st.markdown("**Open live positions**")
            show_df(trades_frame(live_open))
        if live_settled:
            st.markdown("**Settled live trades**")
            show_df(trades_frame(live_settled))
        if not live_open and not live_settled:
            st.caption("No live trades yet.")

    with col_paper:
        st.markdown("### 🧪 Paper (simulated)")
        paper_available = bankroll + paper_realized - paper_open_cost
        c = st.columns(2)
        c[0].metric("Paper bankroll", f"${bankroll:,.2f}")
        c[1].metric("Realized P/L", f"${paper_realized:+,.2f}")
        c2 = st.columns(2)
        c2[0].metric("Open", len(paper_open))
        c2[1].metric("Settled", len(paper_settled))
        st.metric("Paper available", f"${paper_available:,.2f}")
        if paper_settled:
            paper_wins = sum(1 for t in paper_settled if float(t.get("pnl", 0) or 0) > 0)
            st.caption(
                f"Paper win rate: {paper_wins / len(paper_settled):.1%} "
                f"({paper_wins}/{len(paper_settled)})"
            )
        if paper_open:
            st.markdown("**Open paper positions**")
            show_df(trades_frame(paper_open))
        if paper_settled:
            st.markdown("**Settled paper trades**")
            show_df(trades_frame(paper_settled))
        if not paper_open and not paper_settled:
            st.caption("No paper trades yet.")

    st.divider()
    sizing_cols = st.columns(4)
    sizing_cols[0].metric("Active risk budget / trade", f"${risk_budget:,.2f}")
    sizing_cols[1].metric(
        "Hard contract cap (live)", max_contracts_live if live_mode else "—"
    )
    sizing_cols[2].metric("Edge needed at 50¢", f"{edge_mid_pct:.2f}%")
    sizing_cols[3].metric("Daily live loss limit", f"${daily_loss_limit:,.2f}")

    # ------------------------ Report card ------------------------------------
    st.divider()
    st.subheader("Model report card")
    render_report_card(live_trades, _all_paper)

    # ------------------------ Self-calibration --------------------------------
    st.divider()
    st.subheader("Self-calibration")
    render_calibration_learning()

    # ------------------------ Settings change log -----------------------------
    st.divider()
    st.subheader("Settings change log")
    render_settings_log()

    # ------------------------ Calibration (advanced) -------------------------
    with st.expander("Does my model have an edge? (verdict from every recorded market)", expanded=False):
        render_model_verdict(SAVED)

    st.divider()
    st.subheader("Trade activity log")
    if st.session_state.trade_events:
        full_df = merged_trade_log(st.session_state.trade_events)
        f1, f2 = st.columns([3, 2])
        coin_choices = [c for c in ASSETS if c in set(full_df["Coin"])]
        picked_coins = f1.multiselect("Coin", coin_choices, default=coin_choices,
                                      help="Untick or remove coins to hide their trades.",
                                      key="log_coins")
        picked_mode = f2.radio("Mode", ["All", "LIVE", "PAPER"], horizontal=True, key="log_mode")
        event_df = full_df[full_df["Coin"].isin(picked_coins)]
        if picked_mode != "All":
            event_df = event_df[event_df["Mode"] == picked_mode]
        event_df = event_df.reset_index(drop=True)
        settled_df = event_df[event_df["Status"].isin(["WON", "LOST"])]
        pnl = pd.to_numeric(settled_df["Realized P/L ($)"], errors="coerce").sum()
        st.markdown(f"{len(event_df)} trade(s) shown: {len(settled_df)} settled "
                   f"({int((settled_df['Status'] == 'WON').sum())} won), "
                   f"{int((event_df['Status'] == 'OPEN').sum())} open. "
                   f"Realized P/L for these: {money_md(float(pnl))}")
        show_df_logos(event_df)
        st.download_button(
            "Download trade log (CSV)",
            data=event_df.to_csv(index=False).encode("utf-8"),
            file_name="btc_trade_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No trade events recorded yet.")

    with st.expander("Model limitations & notes"):
        st.markdown(
            """
- **Paper and live are fully separated** in metrics, open counts, and history.
- Paper fills use the live orderbook (best ask + slippage, capped at book size).
- Kill-switch uses **live settled P/L only** (Chicago day, midnight to midnight).
- Probability = zero-drift, vol-uncertainty mixture, shrunk toward the Kalshi midpoint.
- Spot is a median of Coinbase/Kraken/Bitstamp/Gemini; still a proxy for CF Benchmarks BRTI.
- If the contract rules mention an average, the final minute's variance is reduced.
- Trade rows are reserved in Supabase before a live order is sent; ambiguous
  order outcomes are flagged REVIEW instead of being dropped.
- Unfilled IOC attempts are not kept as positions.
- Not a validated edge. Use the calibration panel before trusting any P/L.
- Prefer turning LIVE off before sleeping.
            """
        )

except requests.HTTPError as exc:
    st.error(f"Market-data HTTP error: {exc}")
    if getattr(exc, "response", None) is not None:
        st.code(exc.response.text[:1500])
except Exception as exc:
    st.error("The dashboard could not complete this scan.")
    st.exception(exc)
