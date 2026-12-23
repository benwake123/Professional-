"""Turn a list of trades into an equity curve, and size risk.

A trade risks `f` of current equity at entry. If total open risk would exceed `cap`, new trades
that day are scaled down pro rata. P&L is booked on the exit day (realised accounting).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..pricing import montecarlo as mc


def simulate(trades: pd.DataFrame, f: float, cap: float = 0.5, start=None, end=None) -> pd.Series:
    """trades: entry, exit, ret (return on capital at risk), optional w (relative size). Returns daily equity."""
    t = trades.sort_values(["entry", "exit"]).reset_index(drop=True)
    w = t["w"].to_numpy(float) if "w" in t else np.ones(len(t))
    days = pd.bdate_range(start or t.entry.min(), end or t.exit.max())
    ent, ext, r = t.entry.to_numpy(), t.exit.to_numpy(), t.ret.to_numpy(float)
    by_e = {k: np.asarray(v) for k, v in t.groupby("entry").indices.items()}
    by_x = {k: np.asarray(v) for k, v in t.groupby("exit").indices.items()}
    eq, risk, stake = 1.0, 0.0, np.zeros(len(t))
    out = np.empty(len(days))
    for i, d in enumerate(days):
        for j in by_x.get(d, ()):
            eq += stake[j] * r[j]
            risk -= stake[j]
        eq = max(eq, 0.0)
        ix = by_e.get(d)
        if ix is not None and eq > 0:
            want = f * w[ix] * eq
            room = max(cap * eq - risk, 0.0)
            if want.sum() > room:
                want = want * (room / want.sum())
            stake[ix] = want
            risk += want.sum()
        out[i] = eq
    return pd.Series(out, index=days)


def metrics(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = max(len(eq) / 252, 1e-9)
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1.0
    dn = r[r < 0].std()
    return {"cagr": cagr, "sharpe": r.mean() / r.std() * 252 ** .5 if r.std() > 0 else np.nan,
            "sortino": r.mean() / dn * 252 ** .5 if dn > 0 else np.nan, "maxdd": (eq / eq.cummax() - 1).min(),
            "vol": r.std() * 252 ** .5, "final": eq.iloc[-1], "years": yrs}


def growth_curve(trades: pd.DataFrame, fs, cap=0.5, **kw) -> pd.DataFrame:
    return pd.DataFrame([{"f": f, **metrics(simulate(trades, f, cap, **kw))} for f in fs]).set_index("f")


def bootstrap_year(eq: pd.Series, n=20000, block=10, seed=1, horizon=252) -> dict:
    """Distribution of one-year outcomes from block-resampled daily returns."""
    w, dd = mc.path_stats(mc.bootstrap_paths(eq.pct_change().dropna().to_numpy(), horizon, n, block, seed))
    q = np.quantile(w - 1, [.05, .25, .5, .75, .95])
    return {"p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4], "P(loss)": (w < 1).mean(), "P(+100%)": (w >= 2).mean(),
            "P(DD>30%)": (dd < -.3).mean(), "P(DD>50%)": (dd < -.5).mean(), "median_dd": np.median(dd)}
