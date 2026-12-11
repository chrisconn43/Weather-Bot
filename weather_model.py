"""Pure logic for Kalshi daily-high temperature brackets (no Streamlit, no network)."""
import math
import re
from statistics import mean


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def parse_bracket(text):
    """'46° to 47°' -> (46, 47); '56° or below' -> (None, 56); '48° or above' -> (48, None)."""
    t = str(text or "").lower().replace("°", "").replace("º", "")
    m = re.search(r"(-?\d+)\s*(?:or below|or lower|or less)", t)
    if m:
        return None, int(m.group(1))
    m = re.search(r"(-?\d+)\s*(?:or above|or higher|or more)", t)
    if m:
        return int(m.group(1)), None
    m = re.search(r"(-?\d+)\s*(?:to|-|–)\s*(-?\d+)", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def sigma_for(hours_to_peak, is_future_day=False):
    """Forecast error (deg F) used to smooth each ensemble member.
    Shrinks toward a ~0.7F floor (rounding/instrument noise) as the afternoon peak passes."""
    if is_future_day:
        return 2.2
    frac = max(0.0, min(1.0, hours_to_peak / 10.0))
    return 0.7 + 1.5 * frac


def bracket_probs(member_maxes, obs_max_f, brackets, sigma):
    """P(final integer daily high lands in each bracket).

    member_maxes: each ensemble member's forecast max over the REMAINING hours (deg F)
    obs_max_f:    observed max so far today (None for a future day). The final high
                  can never be below it, so the CDF is zero under that floor.
    brackets:     list of (lo, hi) with None for open ends.
    """
    floor_int = None if obs_max_f is None else int(round(obs_max_f))

    def cdf(k):  # P(final integer <= k)
        if floor_int is not None and k < floor_int:
            return 0.0
        return mean(phi((k + 0.5 - m) / sigma) for m in member_maxes)

    out = []
    for lo, hi in brackets:
        upper = 1.0 if hi is None else cdf(hi)
        lower = 0.0 if lo is None else cdf(lo - 1)
        out.append(max(0.01, min(0.99, upper - lower)))
    return out


def fee_per_contract(price):
    return 0.07 * price * (1.0 - price)


def fee_for_order(price, contracts):
    return math.ceil(0.07 * price * (1.0 - price) * contracts * 100.0 - 1e-9) / 100.0


def evaluate(p_model, mid, yes_ask, no_ask, model_weight, slippage, min_edge):
    """Shrink model toward market mid, then find the best side after fee + slippage."""
    p = model_weight * p_model + (1.0 - model_weight) * mid
    best = None
    for side, prob, ask in (("YES", p, yes_ask), ("NO", 1.0 - p, no_ask)):
        if ask is None or not 0 < ask < 1:
            continue
        px = min(ask + slippage, 0.99)
        edge = prob - px - fee_per_contract(px)
        if best is None or edge > best["edge"]:
            best = {"side": side, "price": px, "edge": edge, "prob": prob}
    if best:
        best["trade"] = best["edge"] >= min_edge
        best["p_blend"] = p
    return best


def size_contracts(price, budget):
    q = int(budget / price)
    while q > 0:
        fee = fee_for_order(price, q)
        if price * q + fee <= budget + 1e-9:
            return q, fee, price * q + fee
        q -= 1
    return 0, 0.0, 0.0
