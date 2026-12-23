"""Plain names for the filter's inputs, used on the dashboard."""
from __future__ import annotations

GROUPS = ("Trend", "Recent moves", "Fear", "Calendar")
_sign = lambda v, d=0, unit="": (t := f"{abs(v):.{d}f}", ("" if float(t) == 0 else "+" if v > 0 else "−") + t + unit)[1]                  # no "-0.0", and a real minus sign
_pct = lambda v: _sign(100 * v, 1, "%"); _sd = lambda v: _sign(v, 1, " sd"); _n0 = lambda v: f"{v:.0f}"; _exp = lambda v: f"{2.718281828 ** v:.1f}%"; _yes = lambda v: "yes" if v > .5 else "no"
_ratio = lambda v: _sign(100 * (2.718281828 ** v - 1), 0, "%"); _day = lambda v: ("Mon", "Tue", "Wed", "Thu", "Fri")[int(v) % 5]; _month = lambda v: ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[int(v - 1) % 12]
INPUTS = {
    "trend": ("Distance from 200-day average", 0, _sd), "z63": ("3-month move", 0, _sd), "z126": ("6-month move", 0, _sd), "z252": ("1-year move", 0, _sd), "ma50": ("Distance from 50-day average", 0, _sd), "ma20": ("Distance from 20-day average", 0, _sd), "hi252": ("Below the 1-year high", 0, _pct), "hi20": ("Below the 1-month high", 0, _pct), "lo20": ("Above the 1-month low", 0, _pct), "st_up": ("Calm uptrend", 0, _yes), "st_down": ("Downtrend", 0, _yes),
    "z1": ("Today's move", 1, _sd), "z2": ("2-day move", 1, _sd), "z3": ("3-day move", 1, _sd), "z5": ("1-week move", 1, _sd), "z10": ("2-week move", 1, _sd), "z21": ("1-month move", 1, _sd), "rsi2": ("RSI, 2 days", 1, _n0), "rsi5": ("RSI, 5 days", 1, _n0), "rsi14": ("RSI, 14 days", 1, _n0), "ibs": ("Close within today's range", 1, lambda v: f"{100 * v:.0f}%"), "streak": ("Days in a row", 1, lambda v: _sign(v)), "st_dip": ("Dip in an uptrend", 1, _yes),
    "vix": ("VIX", 2, lambda v: f"{2.718281828 ** v:.1f}"), "vix_1": ("VIX change, 1 day", 2, _ratio), "vix_5": ("VIX change, 1 week", 2, _ratio), "vix_10ma": ("VIX against 2-week average", 2, _ratio), "vix_63ma": ("VIX against 3-month average", 2, _ratio), "vix_pct": ("VIX rank within the year", 2, lambda v: f"{100 * v:.0f}%"), "term": ("VIX against 3-month VIX", 2, lambda v: _sign(100 * v, 0, "%")), "vrp": ("Fear minus actual swings", 2, _ratio), "rv5": ("Actual swings, 1 week", 2, _exp), "rv21": ("Actual swings, 1 month", 2, _exp), "rv63": ("Actual swings, 3 months", 2, _exp), "skew": ("Price of crash insurance (SKEW)", 2, _n0), "stress_days": ("Stressed days this month", 2, _n0), "st_panic": ("Fresh panic", 2, _yes), "st_stale": ("Lingering stress", 2, _yes),
    "dow": ("Day of the week", 3, _day), "tdom": ("Trading day of the month", 3, _n0), "tleft": ("Trading days left this month", 3, _n0), "month": ("Month", 3, _month), "is_qqq": ("It is QQQ", 3, _yes), "is_iwm": ("It is IWM", 3, _yes)}


def show(name: str, value: float) -> str:
    try: return INPUTS[name][2](value)
    except (KeyError, ValueError, OverflowError): return "–"
