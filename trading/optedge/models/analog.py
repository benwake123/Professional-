"""State-conditional scenario engine ("historical analogues").

For a given day it answers: across every past day since 1990, weighted by how closely that day's
market state resembled today's, what did the index and its implied volatility do over the next
h sessions? Returns are stored in units of the implied volatility of the time, so a 1998 or 2008
shock can be replayed at today's volatility level.

Weights blend a kernel on the state with a flat prior:  w = (1-lam)/N + lam*K/sum(K),
lam = n_eff / (n_eff + k0). With few true look-alikes the engine falls back to the full history,
which is what stops it from being confident on thin evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config

STATE = ("trend", "z5", "z2", "vix63", "vrp")
H = 7


def states(close: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Market state at each close. Uses data up to that close only."""
    l = np.log(close); r = l.diff(); sd = r.rolling(63).std(); v = vix.reindex(close.index).ffill(limit=3)
    rv = np.sqrt((r ** 2).ewm(span=21).mean() * 252)
    d = pd.DataFrame({"trend": (l - np.log(close.rolling(200).mean())) / (sd * np.sqrt(200)), "z5": l.diff(5) / (sd * np.sqrt(5)), "z2": l.diff(2) / (sd * np.sqrt(2)),
                      "vix63": np.log(v / v.rolling(63).mean()), "vrp": np.log(v / 100 / rv)})
    return d


@dataclass
class Library:
    dates: np.ndarray      # datetime64[D]
    X: np.ndarray          # standardised state, (n, 5)
    U: np.ndarray          # cumulative return / (iv * sqrt(h/252)), (n, H)
    V: np.ndarray          # cumulative log change of VIX, (n, H)
    mu: np.ndarray
    sd: np.ndarray

    def weights(self, x: np.ndarray, exclude: np.ndarray, bw: float, k0: float) -> tuple[np.ndarray, float]:
        z = np.clip((x - self.mu) / self.sd, -3, 3); ok = ~exclude
        k = np.exp(-.5 * (((self.X - z) / bw) ** 2).sum(1)) * ok; s = k.sum(); neff = s * s / max((k * k).sum(), 1e-300) / 5.0
        lam = neff / (neff + k0); return (1 - lam) * ok / ok.sum() + (lam * k / s if s > 0 else 0.), neff


def implied_scale(close: pd.Series, spx: pd.Series, vix: pd.Series) -> pd.Series:
    """Index implied volatility proxy: VIX scaled by the trailing volatility ratio to the S&P 500."""
    r, rs = np.log(close).diff(), np.log(spx.reindex(close.index)).diff(); k = (r.rolling(63).std() / rs.rolling(63).std()).clip(.8, 2.2)
    return vix.reindex(close.index).ffill(limit=3) / 100 * (k if not np.allclose(r.fillna(0), rs.fillna(0)) else 1.)


def build_library(until=None, syms=("SPX", "NDX"), start="1990-06-01") -> Library:
    X = pd.read_parquet(config.DATA / "index_long.parquet"); cb = pd.read_parquet(config.DATA / "cboe.parquet")
    until = pd.Timestamp(until or config.VALID_END); X = X[X.date <= until]; C = X.pivot(index="date", columns="sym", values="close"); C = C[C.SPX.notna()]; parts = []
    for s in syms:
        c = C[s].dropna(); c = c[c.index >= "1988-06-01"]; st = states(c, cb.vix); iv = implied_scale(c, C.SPX, cb.vix); v = cb.vix.reindex(c.index).ffill(limit=3)
        d = st.copy()
        for h in range(1, H + 1): d[f"u{h}"] = ((c.shift(-h) / c - 1) / (iv * np.sqrt(h / 252))).clip(-8, 8); d[f"v{h}"] = np.log(v.shift(-h) / v)
        parts.append(d[d.index >= start].dropna())
    D = pd.concat(parts); mu, sd = D[list(STATE)].mean().to_numpy(), D[list(STATE)].std().to_numpy()
    return Library(D.index.to_numpy().astype("datetime64[D]"), np.clip((D[list(STATE)].to_numpy() - mu) / sd, -3, 3), D[[f"u{h}" for h in range(1, H + 1)]].to_numpy(), D[[f"v{h}" for h in range(1, H + 1)]].to_numpy(), mu, sd)
