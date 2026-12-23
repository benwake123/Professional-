"""Account simulator for overlapping option trades: whole contracts, premium and margin limits, compounding, marks at every close.

The number of open trades grows with the account by itself: every signal gets a fixed share of today's equity, a signal is skipped when that
share does not buy one contract, and nothing is opened beyond the premium and margin limits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

CALL, SPREAD = 0, 1


@njit(cache=True)
def _run(day0, day1, kind, units, cost, path, n_days, start, share, cap_premium, cap_spread, cap_total, stretch, max_n, ramp_dd, ramp_to):
    """Loop over days: mark, close, open. Returns equity by day, contracts per trade and equity at entry."""
    N = day0.size; eq = np.empty(n_days); n = np.zeros(N, np.int64); at = np.zeros(N); E = start; peak = start; live = np.empty(4096, np.int64); k = 0; ptr = 0; prem = marg = 0.
    use = np.empty(n_days); opened = np.empty(n_days, np.int64)
    for t in range(n_days):
        for q in range(k):
            i = live[q]; h = t - day0[i] - 1; prev = path[i, h - 1] if h > 0 else 0.; E += n[i] * (path[i, h] - prev)
        keep = 0
        for q in range(k):
            i = live[q]
            if day1[i] <= t:
                if kind[i] == CALL: prem -= n[i] * cost[i]
                else: marg -= n[i] * cost[i]
            else: live[keep] = i; keep += 1
        k = keep; E = max(E, 1.); peak = max(peak, E); dd = 1 - E / peak; size = 1. if ramp_dd <= 0 else 1 - (1 - ramp_to) * min(dd / ramp_dd, 1.)
        while ptr < N and day0[ptr] == t:
            i = ptr; ptr += 1
            if not (cost[i] > 0) or day1[i] <= t: continue
            want = share[kind[i]] * units[i] * E * size; m = int(want / cost[i])
            if m == 0 and cost[i] <= stretch * want: m = 1
            m = min(m, max_n); room = cap_total * E - prem - marg
            room = min(room, cap_premium * E - prem if kind[i] == CALL else cap_spread * E - marg)
            m = min(m, int(max(room, 0.) / cost[i]))
            if m <= 0: continue
            n[i] = m; at[i] = E; live[k] = i; k += 1
            if kind[i] == CALL: prem += m * cost[i]
            else: marg += m * cost[i]
        eq[t] = E; use[t] = (prem + marg) / E; opened[t] = k
    return eq, n, at, use, opened


def simulate(trades: pd.DataFrame, path: np.ndarray, dates: pd.DatetimeIndex, start=25_000., call_share=.02, spread_share=.08, cap_premium=.45, cap_spread=.5, cap_total=.95, stretch=1.5, max_n=100_000, ramp_dd=0., ramp_to=1.):
    """`trades`: day0, day1 (row numbers in `dates`), kind, units, cost (dollars per contract at risk), sorted by day0. `path`: dollars of P&L per contract at each later close.
    Returns (equity series, trades with contracts and P&L, daily capital use)."""
    eq, n, at, use, op = _run(trades.day0.to_numpy(np.int64), trades.day1.to_numpy(np.int64), trades.kind.to_numpy(np.int64), trades.units.to_numpy(float), trades.cost.to_numpy(float), np.ascontiguousarray(path, dtype=np.float64), len(dates), float(start), np.array([call_share, spread_share]), cap_premium, cap_spread, cap_total, stretch, max_n, ramp_dd, ramp_to)
    last = path[np.arange(len(trades)), trades.day1.to_numpy() - trades.day0.to_numpy() - 1]; T = trades.assign(contracts=n, equity=at, pnl=n * last, ret=last / trades.cost); return pd.Series(eq, dates), T[T.contracts > 0], pd.DataFrame({"use": use, "open": op}, dates)


def stats(e: pd.Series, T: pd.DataFrame | None = None) -> dict:
    r = e.pct_change().fillna(0); yrs = len(e) / 252; dd = e / e.cummax() - 1; y = e.resample("YE").last(); y = y / np.r_[e.iloc[0], y.to_numpy()[:-1]] - 1; out = {"CAGR": (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0., "vol": r.std() * np.sqrt(252), "maxdd": dd.min(), "worst_day": r.min(), "years>=100%": int((y >= 1).sum()), "losing years": int((y < 0).sum()), "years": len(y)}
    if T is not None and len(T): out |= {"trades/yr": len(T) / yrs, "win": (T.pnl > 0).mean(), "held": (T.day1 - T.day0).mean()}
    return out
