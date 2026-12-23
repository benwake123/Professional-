"""What the big mixed funds are about to do, from daily closes.

Many funds keep 60% in stocks and 40% in bonds. When the mix has drifted they sell what went up and buy what lagged. Two rules use that:

`hunger`  follows 26 such funds that differ only in how much drift they allow (0 to 2.5 points) and averages how far they are from 60%. Near 1 means they hold
          unusually few stocks and have to buy: calls are bought in double size then.
`lead`    how far stocks were ahead of long bonds between the last close of the month before and the 15th trading day. After such months bonds are bought into
          the last close and give it back in the first days of the next month: that is when the bond put is bought.

The papers behind both are listed in reports/RESEARCH.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIX, DRIFTS = .60, np.arange(26) / 1000
WINDOW, LEAST = 750, 250             # today is compared with the last three years
DAY = 15                             # trading day of the month at which stocks and bonds are compared


def gap(stocks: pd.Series, bonds: pd.Series) -> pd.Series:
    """Average distance of the 26 funds from 60% stocks at every close, in points of the portfolio. A fund that has reached its limit is back at 60% the next day."""
    d = pd.concat([stocks, bonds], axis=1, keys=["s", "b"]).dropna(); r = d.pct_change().fillna(0.).to_numpy(); w = np.full(len(DRIFTS), MIX); out = np.empty(len(d))
    for i, (a, b) in enumerate(r):
        s = w * (1 + a); w = s / (s + (1 - w) * (1 + b)); g = w - MIX; out[i] = g.mean(); w = np.where(np.abs(g) >= DRIFTS - 1e-12, MIX, w)
    return pd.Series(100 * out, d.index)


def hunger(g: pd.Series) -> pd.Series:
    """Share of the last three years in which the funds held at least as many stocks as now."""
    return (-g).rolling(WINDOW, min_periods=LEAST).rank(pct=True)


def lead(stocks: pd.Series, bonds: pd.Series, day: int = DAY) -> pd.Series:
    """For every last session of a month: how far stocks were ahead of bonds from the month-end before to trading day `day`, in percent. Index: the last session of the month."""
    d = pd.concat([stocks, bonds], axis=1, keys=["s", "b"]).dropna(); m = d.index.to_period("M"); e = np.flatnonzero(np.r_[m[1:] != m[:-1], True]); s, b = d.s.to_numpy(), d.b.to_numpy(); o = {}
    for a, z in zip(e[:-1], e[1:]):
        if m[z] == m[a] + 1 and a + day <= z: o[d.index[z]] = 100 * (s[a + day] / s[a] - b[a + day] / b[a])
    return pd.Series(o, dtype=float)
