"""Attach engine forecasts to structure-panel rows (research) or to live candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..backtest.costs import DELTA_EDGES, DTE_EDGES
from ..backtest.structures import STRUCTURES
from ..pricing.black_scholes import implied_vol
from .analog import STATE, Library, implied_scale, states
from .engine import CAL, NODES, RESP_T, binning, evaluate, response

INDEX = {"SPY": "SPX", "QQQ": "NDX"}
SLOT = {"w1": 1, "w2": 2, "m1": 3}


def market_state(sym: str, dates: pd.DatetimeIndex):
    X = pd.read_parquet(config.DATA / "index_long.parquet"); C = X[X.date <= dates.max()].pivot(index="date", columns="sym", values="close"); C = C[C.SPX.notna()]; cb = pd.read_parquet(config.DATA / "cboe.parquet")
    c = C[INDEX[sym]].dropna(); return states(c, cb.vix).reindex(dates), implied_scale(c, C.SPX, cb.vix).reindex(dates)


def node_probs(L: Library, B, S: np.ndarray, dates: np.ndarray, mode: str, bw: float, k0: float) -> np.ndarray:
    """mode 'loyo' removes the whole calendar year around each date; 'past' keeps only outcomes finished before it."""
    P = np.zeros((len(dates), B.shape[1])); yr = dates.astype("datetime64[Y]"); d15 = np.timedelta64(15, "D")
    for i in range(len(dates)):
        if not np.isfinite(S[i]).all(): continue
        ex = (L.dates >= yr[i].astype("datetime64[D]") - d15) & (L.dates < (yr[i] + 1).astype("datetime64[D]") + d15) if mode == "loyo" else L.dates > dates[i] - d15
        w, _ = L.weights(S[i], ex, bw, k0); P[i] = B.T @ w
    return P


def leg_arrays(P: pd.DataFrame):
    n = len(P); k = P[["k1", "k2", "k3", "k4"]].to_numpy(float); cp, side, qty, nl = np.zeros((n, 4), np.int64), np.zeros((n, 4), np.int64), np.zeros((n, 4), np.int64), np.zeros(n, np.int64)
    for name, idx in P.groupby("struct").indices.items():
        for l, leg in enumerate(STRUCTURES[name]): side[idx, l], cp[idx, l], qty[idx, l] = leg[0], leg[1], leg[3]
        nl[idx] = len(STRUCTURES[name])
    return np.nan_to_num(k, nan=1.0), cp, side, qty, nl


def leg_anchor(P: pd.DataFrame, ch, Z: np.ndarray) -> np.ndarray:
    """Market IV of each leg minus the fitted smile at entry, so every contract starts at its own market price."""
    k, cp, _, _, nl = leg_arrays(P); day = ch.dates.get_indexer(P.date); slot = P.bucket.map(SLOT).to_numpy(); e = ch.days[day].astype(np.int64) + P.dte.to_numpy(np.int64); off = np.zeros((len(P), 4))
    for l in range(4):
        m = nl > l; j = ch.find(day[m], e[m], k[m, l], cp[m, l]); mid = np.where(j >= 0, .5 * (ch.c["bid"][j].astype(float) + ch.c["ask"][j].astype(float)), np.nan); z = Z[day[m], slot[m]]
        F, T = z[:, 1], P.dte.to_numpy()[m] / 365.0; iv = implied_vol(mid, F, k[m, l], T, 0.0, 0.0, cp[m, l]); x = np.clip(np.log(k[m, l] / F) / (z[:, 2] * np.sqrt(T)), -4, 4)
        off[m, l] = np.clip(np.nan_to_num(iv - z[:, 2] * np.clip(1 + z[:, 3] * x + z[:, 4] * x * x, .5, 3.0)), -.10, .10)
    return off


def score_panel(P: pd.DataFrame, sym: str, ch, Z: np.ndarray, L: Library, table: np.ndarray, h: int = 5, mode: str = "loyo", bw: float = 1.0, k0: float = 30.0, fee: float = .0005, flat: bool = False, fmax: float = .8) -> pd.DataFrame:
    dates = ch.dates; S, iv0 = market_state(sym, dates); B = binning(L, h); pr = node_probs(L, B, S[list(STATE)].to_numpy(), dates.to_numpy().astype("datetime64[D]"), mode, bw, 1e12 if flat else k0)
    k, cp, side, qty, nl = leg_arrays(P); day = dates.get_indexer(P.date)
    o = evaluate(day.astype(np.int64), P.bucket.map(SLOT).to_numpy(np.int64), k, cp, side, qty, nl, leg_anchor(P, ch, Z), P.entry.to_numpy(float), P.maxloss.to_numpy(float), P.spot.to_numpy(float), Z, iv0.to_numpy(float), pr, NODES, RESP_T, response(sym, h), float(CAL[h]), h, table, DELTA_EDGES, DTE_EDGES.astype(float), fee, fmax)
    return pd.DataFrame(o, P.index, ["ev", "esd", "pwin", "kelly", "growth"])
