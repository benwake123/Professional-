"""What the big mixed funds are about to do, from daily closes.

Many funds keep 60% in stocks and 40% in bonds. When the mix has drifted they sell what went up and buy what lagged. The challenger uses that twice:

`hunger`  follows 26 such funds that differ only in how much drift they allow (0 to 2.5 points) and averages how far they are from 60%. Near 1 means they hold
          unusually few stocks and have to buy: calls are bought in double size then.
`lead`    how far stocks were ahead of long bonds between the last close of the month before and the 15th trading day. After such months bonds are bought into
          the last close and give it back in the first days of the next month: that is when the bond put is bought.

The papers behind both are listed in reports/RESEARCH.md. Research and the live system call the same functions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

MIX, DRIFTS = .60, np.arange(26) / 1000
WINDOW, LEAST = 750, 250             # today is compared with the last three years
DAY = 15                             # trading day of the month at which stocks and bonds are compared


@njit(cache=True)
def _walk(rs, rb, mix, drifts):
    """Share of stocks in every fund at every close. A fund that has drifted as far as it allows is back at its mix the next day."""
    out = np.empty((rs.size, drifts.size)); w = np.full(drifts.size, mix)
    for i in range(rs.size):
        for j in range(drifts.size):
            s = w[j] * (1 + rs[i]); w[j] = s / (s + (1 - w[j]) * (1 + rb[i])); out[i, j] = w[j]
            if abs(w[j] - mix) >= drifts[j] - 1e-12: w[j] = mix
    return out


def funds(stocks: pd.Series, bonds: pd.Series) -> pd.DataFrame:
    """Share of stocks in each of the 26 funds at every close, in percent."""
    d = pd.concat([stocks, bonds], axis=1, keys=["s", "b"]).dropna(); r = d.pct_change().fillna(0.).to_numpy(); return pd.DataFrame(100 * _walk(r[:, 0], r[:, 1], MIX, DRIFTS), d.index)


def gap(stocks: pd.Series, bonds: pd.Series) -> pd.Series:
    """Average distance of the funds from 60% stocks, in points of the portfolio."""
    return funds(stocks, bonds).mean(axis=1) - 100 * MIX


def hunger(g: pd.Series) -> pd.Series:
    """Share of the last three years in which the funds held at least as many stocks as now."""
    return (-g).rolling(WINDOW, min_periods=LEAST).rank(pct=True)


def lead(stocks: pd.Series, bonds: pd.Series, day: int = DAY) -> pd.Series:
    """For every last session of a month: how far stocks were ahead of bonds from the month-end before to trading day `day`, in percent. The newest month counts as soon as it has that many days."""
    d = pd.concat([stocks, bonds], axis=1, keys=["s", "b"]).dropna(); m = d.index.to_period("M"); e = np.flatnonzero(np.r_[m[1:] != m[:-1], True]); s, b = d.s.to_numpy(), d.b.to_numpy(); o = {}
    for a, z in zip(e[:-1], e[1:]):
        if m[z] == m[a] + 1 and a + day <= z: o[d.index[z]] = 100 * (s[a + day] / s[a] - b[a + day] / b[a])
    return pd.Series(list(o.values()), pd.DatetimeIndex(list(o)), dtype=float)


def today(stocks: pd.Series, bonds: pd.Series, long: pd.Series, keep: int = 250) -> dict | None:
    """All of it as of the newest close, for the challenger and its page. None if a price is missing."""
    if min(len(stocks), len(bonds), len(long)) < 2 or not stocks.index[-1] == bonds.index[-1] == long.index[-1]: return None
    F = funds(stocks, bonds); g = F.mean(axis=1) - 100 * MIX; h = hunger(g); x = lead(stocks, long); d = pd.concat([stocks, long], axis=1, keys=["s", "b"]).dropna(); m = d.index.to_period("M"); old = d[m < m[-1]]; first = old.iloc[-1] if len(old) else d.iloc[0]; before = x[x.index <= old.index[-1]] if len(old) else x[:0]
    return {"gap": float(g.iloc[-1]), "hunger": float(h.iloc[-1]) if np.isfinite(h.iloc[-1]) else None, "funds": F.iloc[-keep:].round(2).to_numpy().tolist(), "limits": (100 * DRIFTS).round(1).tolist(), "lead": float(x.iloc[-1]) if len(x) and x.index[-1] == d.index[-1] else None, "before": float(before.iloc[-1]) if len(before) else None, "day": len(d) - len(old),
            "month": {"stocks": float(100 * (d.s.iloc[-1] / first.s - 1)), "bonds": float(100 * (d.b.iloc[-1] / first.b - 1))}, "past": [[t.strftime("%Y-%m-%d"), round(float(a), 3), round(float(b), 3)] for t, a, b in zip(g.index[-keep:], g.iloc[-keep:], h.iloc[-keep:].fillna(.5))]}
