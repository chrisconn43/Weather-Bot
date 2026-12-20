"""
NYC Daily High Edge: Kalshi KXHIGHNY scanner + PAPER trader (Streamlit).

Optional Supabase table for logging (paper trades survive restarts):

  create table weather_paper_trades (
    trade_id text primary key, entered_at timestamptz, event_date text,
    ticker text, bracket text, side text, contracts int, entry_price float8,
    total_cost float8, model_p float8, edge float8,
    status text default 'OPEN', result text, pnl float8 default 0);
  create unique index one_open_per_side on weather_paper_trades (ticker, side)
    where status = 'OPEN';

Secrets (optional): SUPABASE_URL, SUPABASE_KEY, CONTACT_EMAIL (for the NWS User-Agent).
Market data is public, so no Kalshi keys are needed. This version never places real orders.
"""
import uuid
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from weather_model import (bracket_probs, evaluate, parse_bracket, sigma_for,
                           size_contracts)

st.set_page_config(page_title="NYC High Edge", page_icon="🌡️", layout="wide")
st_autorefresh(interval=120_000, key="wx_refresh")

KALSHI = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXHIGHNY"
LAT, LON = 40.7789, -73.9692  # Central Park (KNYC)
TZ = ZoneInfo("America/New_York")
CONTACT = st.secrets.get("CONTACT_EMAIL", "you@example.com")
HEADERS = {"User-Agent": f"KalshiWeatherResearch/1.0 ({CONTACT})"}

st.title("🌡️ NYC Daily High Edge")
st.caption("Ensemble forecast + live KNYC observations vs. Kalshi brackets · paper trading only")

# ---------------------------- Supabase (optional) ----------------------------
supabase = None
try:
    from supabase import create_client
    supabase = create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])
except Exception:
    pass

if "trades" not in st.session_state:
    st.session_state.trades = []
    if supabase:
        try:
            st.session_state.trades = (
                supabase.table("weather_paper_trades").select("*").execute().data or []
            )
        except Exception as exc:
            st.warning(f"Could not load trades from Supabase: {exc}")


def save_trade(t):
    """Insert; the unique index (ticker, side) while OPEN blocks duplicates."""
    if supabase:
        try:
            supabase.table("weather_paper_trades").insert(t).execute()
        except Exception:
            return False
    elif any(x["ticker"] == t["ticker"] and x["side"] == t["side"] and x["status"] == "OPEN"
             for x in st.session_state.trades):
        return False
    st.session_state.trades.append(t)
    return True


def update_trade(t):
    if supabase:
        try:
            supabase.table("weather_paper_trades").update(
                {"status": t["status"], "result": t["result"], "pnl": t["pnl"]}
            ).eq("trade_id", t["trade_id"]).execute()
        except Exception as exc:
            st.warning(f"Supabase update failed: {exc}")


# ---------------------------- Data fetchers ----------------------------------
@st.cache_data(ttl=30, show_spinner=False)
def get_markets():
    out, cursor = [], None
    for _ in range(5):
        params = {"series_ticker": SERIES, "status": "open", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        r = requests.get(f"{KALSHI}/markets", params=params, headers=HEADERS, timeout=12)
        r.raise_for_status()
        d = r.json()
        out += d.get("markets", [])
        cursor = d.get("cursor")
        if not cursor:
            break
    return out


@st.cache_data(ttl=600, show_spinner=False)
def get_ensemble():
    """Hourly 2m temps (deg F) per ensemble member from Open-Meteo (GFS + ECMWF)."""
    r = requests.get(
        "https://ensemble-api.open-meteo.com/v1/ensemble",
        params={"latitude": LAT, "longitude": LON, "hourly": "temperature_2m",
                "models": "gfs025,ecmwf_ifs025", "temperature_unit": "fahrenheit",
                "timezone": "America/New_York", "forecast_days": 3},
        headers=HEADERS, timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    times = [datetime.fromisoformat(t).replace(tzinfo=TZ) for t in h["time"]]
    members = {k: v for k, v in h.items() if k.startswith("temperature_2m")}
    return times, members


@st.cache_data(ttl=120, show_spinner=False)
def get_obs_max(day_iso):
    """Running observed high (deg F) at KNYC since local midnight, from NWS."""
    day = datetime.fromisoformat(day_iso).replace(tzinfo=TZ)
    r = requests.get("https://api.weather.gov/stations/KNYC/observations",
                     params={"start": day.isoformat(), "limit": 200},
                     headers=HEADERS, timeout=15)
    r.raise_for_status()
    temps = [f["properties"]["temperature"]["value"] for f in r.json().get("features", [])
             if f["properties"]["temperature"]["value"] is not None]
    if not temps:
        return None, 0
    return max(temps) * 9 / 5 + 32, len(temps)


@st.cache_data(ttl=600, show_spinner=False)
def get_nws_high(day_iso):
    try:
        p = requests.get(f"https://api.weather.gov/points/{LAT},{LON}", headers=HEADERS, timeout=12).json()
        periods = requests.get(p["properties"]["forecast"], headers=HEADERS, timeout=12).json()["properties"]["periods"]
        for per in periods:
            if per["isDaytime"] and per["startTime"][:10] == day_iso[:10]:
                return float(per["temperature"])
    except Exception:
        pass
    return None


@st.cache_data(ttl=30, show_spinner=False)
def get_market(ticker):
    r = requests.get(f"{KALSHI}/markets/{ticker}", headers=HEADERS, timeout=10)
    r.raise_for_status()
    return r.json().get("market", {})


def px(m, key):
    v = m.get(f"{key}_dollars")
    if v not in (None, ""):
        return float(v)
    c = m.get(key)
    return None if c in (None, "") else float(c) / 100.0


# ---------------------------- Sidebar ----------------------------------------
with st.sidebar:
    st.header("Settings")
    model_weight = st.slider("Model weight (vs market mid)", 0, 100, 60, 5) / 100
    min_edge = st.slider("Min edge after fees (%)", 1, 20, 6) / 100
    slippage = st.slider("Paper slippage (¢)", 0, 5, 1) / 100
    max_spread = st.slider("Max bid-ask spread (¢)", 1, 30, 8) / 100
    max_gap = st.slider("Max model-vs-market gap (pts)", 5, 60, 20) / 100
    bankroll = st.number_input("Paper bankroll ($)", 100.0, 100000.0, 1000.0, 50.0)
    risk_pct = st.slider("Risk per trade (% bankroll)", 0.5, 5.0, 1.0, 0.5) / 100
    include_tomorrow = st.checkbox("Include tomorrow's market", False)
    auto_trade = st.toggle("Auto paper-trade signals", False)

now = datetime.now(TZ)
today = now.date()
days = [today] + ([today + timedelta(days=1)] if include_tomorrow else [])

# ---------------------------- Load data --------------------------------------
try:
    markets = get_markets()
    times, members = get_ensemble()
except Exception as exc:
    st.error(f"Data fetch failed: {exc}")
    st.stop()

try:
    obs_max, n_obs = get_obs_max(datetime.combine(today, datetime.min.time()).isoformat())
except Exception as exc:
    obs_max, n_obs = None, 0
    st.warning(f"No KNYC observations ({exc}); running on forecast only.")

# ---------------------------- Scan -------------------------------------------
for day in days:
    is_today = day == today
    event = f"{SERIES}-{day.strftime('%y%b%d').upper()}"
    ev_markets = [m for m in markets if m.get("event_ticker") == event]
    st.subheader(f"{day.strftime('%a %b %d')} · {event}")
    if not ev_markets:
        st.info("No open markets for this date yet.")
        continue

    # Ensemble: each member's max over the REMAINING hours of the day
    start = now.replace(minute=0, second=0, microsecond=0) if is_today else None
    idx = [i for i, t in enumerate(times)
           if t.date() == day and (start is None or t >= start)]
    member_maxes = [max(v[i] for i in idx if v[i] is not None)
                    for v in members.values() if any(v[i] is not None for i in idx)] if idx else []
    if is_today and obs_max is not None and not member_maxes:
        member_maxes = [obs_max]  # day is basically over: observation decides it
    if not member_maxes:
        st.warning("No ensemble data for this date.")
        continue

    hours_to_peak = max(0.0, 17 - (now.hour + now.minute / 60)) if is_today else 24
    sigma = sigma_for(hours_to_peak, is_future_day=not is_today)
    floor = obs_max if is_today else None

    rows = []
    for m in ev_markets:
        label = m.get("yes_sub_title") or m.get("subtitle") or m.get("title")
        br = parse_bracket(label)
        if br is None:
            continue
        rows.append((m, label, br))
    rows.sort(key=lambda r: (r[2][0] is not None, r[2][0] if r[2][0] is not None else -999))
    probs = bracket_probs(member_maxes, floor, [r[2] for r in rows], sigma)

    c = st.columns(4)
    c[0].metric("Observed high so far", f"{obs_max:.1f}°F" if (is_today and obs_max) else "—",
                f"{n_obs} obs" if is_today else None, delta_color="off")
    c[1].metric("Ensemble mean (remaining)", f"{sum(member_maxes) / len(member_maxes):.1f}°F",
                f"{len(member_maxes)} members", delta_color="off")
    nws = get_nws_high(day.isoformat())
    c[2].metric("NWS forecast high", f"{nws:.0f}°F" if nws else "—")
    c[3].metric("σ used", f"{sigma:.1f}°F")

    table = []
    for (m, label, br), p in zip(rows, probs):
        ya, yb = px(m, "yes_ask"), px(m, "yes_bid")
        if ya is None or yb is None or ya - yb > max_spread:
            table.append({"Bracket": label, "Bid": yb, "Ask": ya, "Mkt %": None,
                          "Model %": p * 100, "Edge %": None, "Signal": "no/wide market"})
            continue
        mid = (ya + yb) / 2
        ev = evaluate(p, mid, ya, 1.0 - yb, model_weight, slippage, min_edge)
        suspect = abs(p - mid) > max_gap  # huge disagreement = probably model error, not edge
        if ev and ev["trade"] and suspect:
            ev["trade"] = False
            sig = "SKIP: model far from market"
        else:
            sig = f"BUY {ev['side']} @ {ev['price']:.2f}" if ev and ev["trade"] else "—"
        table.append({"Bracket": label, "Bid": yb, "Ask": ya, "Mkt %": mid * 100,
                      "Model %": p * 100,
                      "Edge %": ev["edge"] * 100 if ev else None, "Signal": sig})

        if auto_trade and ev and ev["trade"]:
            open_n = sum(1 for t in st.session_state.trades
                         if t["event_date"] == str(day) and t["status"] == "OPEN")
            if open_n < 3:
                qty, fee, cost = size_contracts(ev["price"], bankroll * risk_pct)
                if qty:
                    save_trade({"trade_id": uuid.uuid4().hex[:10].upper(),
                                "entered_at": now.isoformat(), "event_date": str(day),
                                "ticker": m["ticker"], "bracket": label, "side": ev["side"],
                                "contracts": qty, "entry_price": ev["price"],
                                "total_cost": cost, "model_p": p, "edge": ev["edge"],
                                "status": "OPEN", "result": None, "pnl": 0.0})

    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True,
                 column_config={"Bid": st.column_config.NumberColumn(format="$%.2f"),
                                "Ask": st.column_config.NumberColumn(format="$%.2f"),
                                "Mkt %": st.column_config.NumberColumn(format="%.0f%%"),
                                "Model %": st.column_config.NumberColumn(format="%.0f%%"),
                                "Edge %": st.column_config.NumberColumn(format="%.1f%%")})

# ---------------------------- Settle paper trades ----------------------------
for t in st.session_state.trades:
    if t["status"] != "OPEN":
        continue
    try:
        mk = get_market(t["ticker"])
    except Exception:
        continue
    res = (mk.get("result") or "").lower()
    if res in ("yes", "no"):
        won = res == t["side"].lower()
        t["status"], t["result"] = "SETTLED", res.upper()
        t["pnl"] = (t["contracts"] if won else 0.0) - t["total_cost"]
        update_trade(t)

# ---------------------------- Paper trade log --------------------------------
st.subheader("Paper trades")
trades = st.session_state.trades
if trades:
    df = pd.DataFrame(trades)
    settled = df[df["status"] == "SETTLED"]
    c = st.columns(3)
    c[0].metric("Open", int((df["status"] == "OPEN").sum()))
    c[1].metric("Settled", len(settled))
    c[2].metric("Realized P/L", f"${settled['pnl'].sum():+,.2f}" if len(settled) else "$0.00")
    st.dataframe(df[["entered_at", "bracket", "side", "contracts", "entry_price",
                     "model_p", "edge", "status", "result", "pnl"]].iloc[::-1],
                 hide_index=True, use_container_width=True)
else:
    st.caption("No paper trades yet. Turn on auto paper-trade in the sidebar.")

st.caption("Resolution: NWS Daily Climate Report for Central Park. Always confirm the live "
           "market's rules_primary, since Kalshi has amended the source before. "
           "Hourly obs can miss the true 5-minute peak, so the observed floor may read slightly low.")
