"""Day-by-day account simulation with overlapping option trades, marked at liquidation value.

Every open trade is valued each evening at what it would cost to close it (after spread and fees),
so drawdowns include trades that later recover. Risk = most the open trades can lose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run(T: pd.DataFrame, dates: pd.DatetimeIndex, hold: int = 5, cap_total: float = .30, cap_day: float = .10, delay: int = 0, exits: np.ndarray | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """T needs columns date, frac (risk as fraction of equity), p1..p7 (cumulative P&L / max loss).

    exits: optional per-trade session count to leave (1..7), otherwise `hold`.
    Returns (equity curve starting at 1, trade log).
    """
    T = T.sort_values("date").reset_index(drop=True); pos = dates.get_indexer(T.date); P = T[[f"p{i}" for i in range(1, 8)]].to_numpy(float); P = np.maximum(P, -1.05)
    P = pd.DataFrame(P).ffill(axis=1).fillna(0.0).to_numpy(); ex = np.full(len(T), hold) if exits is None else np.asarray(exits); by = {}
    for i, d in enumerate(pos): by.setdefault(d, []).append(i)
    eq, cash = np.ones(len(dates)), 1.0; live: list[list] = []; log = []
    for d in range(len(dates)):
        mtm = 0.0; keep = []
        for t in live:                                            # t = [trade index, entry day, dollars at risk]
            h = d - t[1]; v = t[2] * P[t[0], h - 1]
            if h >= ex[t[0]] or h >= 7: cash += v; log.append((t[0], dates[t[1]], dates[d], t[2], v, h))
            else: mtm += v; keep.append(t)
        live = keep; E = max(cash + mtm, 1e-9); eq[d] = E
        used = sum(t[2] for t in live) / E; new = 0.0
        for i in by.get(d, ()):
            f = min(T.frac[i], cap_total - used, cap_day - new)
            if f > 1e-6: live.append([i, d, f * E]); used += f; new += f
    L = pd.DataFrame(log, columns=["i", "entry", "exit", "risk", "pnl", "held"]); L["r"] = L.pnl / L.risk
    return pd.Series(eq, dates), L


def stats(eq: pd.Series, a=None, b=None) -> dict:
    e = eq[a:b]; r = e.pct_change().dropna(); y = len(r) / 252; dd = (e / e.cummax() - 1).min()
    return {"CAGR%": 100 * ((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), "vol%": 100 * r.std() * np.sqrt(252), "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0., "maxDD%": 100 * dd}
