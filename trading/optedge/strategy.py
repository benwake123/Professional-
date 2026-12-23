"""The strategy, in one place. Research, the holdout test and the live signal all call these functions.

Each evening, for SPY and QQQ:
  panic / dip   -> open one trade per day while the state lasts (up to 5 per ETF)
  stale         -> same trade as panic, half size
  up            -> keep one trade open, half size
  down          -> no trade
Exit after 5 sessions (one week), or on day 3 or 4 when the exit policy sees nothing left to wait for.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features.regime import FRESH_MAX, classify
from .mdp.exit_policy import ExitMDP

SYMS = ("SPY", "QQQ")
BUCKET = "w2"                                                      # 11-20 days to expiry, nearest 14
TRADE = {"panic": "bull_rr_25_30_10", "dip": "put_credit_35_10", "stale": "bull_rr_25_30_10", "up": "bull_rr_35_35_10"}
SIZE = {"panic": 1.0, "dip": 1.0, "stale": 0.5, "up": 0.5}
MAX_OPEN = {"panic": 5, "dip": 5, "stale": 5, "up": 1}             # per ETF; stress states share the same five slots


@dataclass
class Spec:
    risk: float = .03                                              # most one full-size trade can lose, fraction of the account
    cap_total: float = .35                                         # most all open trades together can lose
    trade: dict = field(default_factory=lambda: dict(TRADE))
    size: dict = field(default_factory=lambda: dict(SIZE))
    syms: tuple = SYMS
    delay: int = 0                                                 # 1 = act on yesterday's signal
    hold: int = 5


def attach(P: pd.DataFrame, close: pd.Series, vix: pd.Series, vix3m: pd.Series, delay: int = 0) -> pd.DataFrame:
    """Add the entry-day state and the path of P&L, index move, VIX change and state for each candidate trade of one ETF."""
    R = classify(close, vix, vix3m, FRESH_MAX); P = P.copy(); P["state"] = R.state.shift(delay).reindex(P.date).to_numpy(); i = close.index.get_indexer(P.date); lc, v, s = np.log(close.to_numpy()), R.vix.to_numpy(), R.state.to_numpy(); sd = np.log(close).diff().rolling(63).std().to_numpy()[i]; n = len(close)
    for h in range(1, 8):
        j = np.minimum(i + h, n - 1); ok = i + h < n; P[f"V{h}"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8); P[f"m{h}"] = np.where(ok, (lc[j] - lc[i]) / (sd * np.sqrt(5)), np.nan); P[f"d{h}"] = np.where(ok, np.log(v[j] / v[i]), np.nan); P[f"s{h}"] = s[j]
    return P


def paths(D: pd.DataFrame):
    return tuple(D[[f"{k}{h}" for h in range(1, 8)]].to_numpy() for k in ("V", "m", "d", "s"))


def eligible(D: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    return D[D.sym.isin(spec.syms) & (D.bucket == BUCKET) & (D.struct == D.state.map(spec.trade))].sort_values(["date", "sym"]).reset_index(drop=True)


def fit_exit(D: pd.DataFrame) -> ExitMDP:
    d = D.dropna(subset=["V3", "V4", "V5"]); return ExitMDP().fit(*paths(d))


def simulate(D: pd.DataFrame, dates: pd.DatetimeIndex, spec: Spec, exit_day: np.ndarray) -> tuple[pd.Series, pd.DataFrame]:
    """Account marked every evening at liquidation value. D = eligible trades, exit_day = sessions each would be held."""
    V = pd.DataFrame(D[[f"V{h}" for h in range(1, 8)]].to_numpy(float)).ffill(axis=1).fillna(0.).to_numpy(); pos = dates.get_indexer(D.date); by: dict[int, list[int]] = {}
    for i, d in enumerate(pos):
        if d >= 0: by.setdefault(d, []).append(i)
    sym, st = D.sym.to_numpy(), D.state.to_numpy(); cash, eq, live, log = 1.0, np.ones(len(dates)), [], []
    for d in range(len(dates)):
        keep, mtm = [], 0.0
        for i, d0, amt in live:
            h = d - d0; v = amt * V[i, h - 1]
            if h >= exit_day[i]: cash += v; log.append((i, dates[d0], dates[d], sym[i], st[i], D.struct[i], amt, v, v / amt, h))
            else: mtm += v; keep.append((i, d0, amt))
        live = keep; E = max(cash + mtm, 1e-9); eq[d] = E
        for i in by.get(d, ()):
            group = ("up",) if st[i] == "up" else ("panic", "dip", "stale"); n = sum(sym[j] == sym[i] and st[j] in group for j, _, _ in live); f = min(spec.risk * spec.size[st[i]], spec.cap_total - sum(a for _, _, a in live) / E)
            if n < MAX_OPEN[st[i]] and f > 1e-4: live.append((i, d, f * E))
    return pd.Series(eq, dates), pd.DataFrame(log, columns=["i", "entry", "exit", "sym", "state", "struct", "risk", "pnl", "r", "held"])
