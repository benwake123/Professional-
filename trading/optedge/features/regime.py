"""Market state used by every strategy rule. Known at the close of each day; needs only the ETF price, VIX and VIX3M.

panic : the VIX curve is inverted (VIX above VIX3M). Before VIX3M existed: VIX 22% above its 3-month mean.
dip   : uptrend, and the last 5 sessions fell by more than one normal 5-session move.
up    : close above its 200-day average.
down  : everything else.
stale : panic or dip, but with more than FRESH_MAX stress days in the last 21 sessions.

Fear is overpriced when it is new. Buying fresh stress worked in 26 of 33 years on the S&P 500
(1990-2022, including 1990-2007 which the options research never used); buying stress that had
lingered did not (s60, s61). FRESH_MAX = 5 is the middle of a plateau that runs from 3 to 8.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATES = ("panic", "dip", "up", "stale", "down")
FRESH_MAX = 5


def classify(close: pd.Series, vix: pd.Series, vix3m: pd.Series, fresh_max: int | None = None) -> pd.DataFrame:
    """fresh_max=None keeps the raw four states (used by the studies that led to the freshness rule)."""
    l = np.log(close); sd = l.diff().rolling(63).std(); v = vix.reindex(close.index).ffill(limit=3); v3 = vix3m.reindex(close.index).ffill(limit=3)
    ma = close.rolling(200, min_periods=150).mean(); z5 = l.diff(5) / (sd * np.sqrt(5)); ts = np.log(v / v3); pan = (ts > 0) | (ts.isna() & (v / v.rolling(63).mean() > 1.22)); up = close > ma
    s = pd.Series(np.select([pan, up & (z5 < -1), up], ["panic", "dip", "up"], "down"), close.index); stress = s.isin(["panic", "dip"]); n = stress.rolling(21, min_periods=1).sum()
    if fresh_max is not None: s = s.mask(stress & (n > fresh_max), "stale")
    return pd.DataFrame({"state": s, "z5": z5, "trend": l - np.log(ma), "term": ts, "vix": v, "stress_days": n}, index=close.index)
