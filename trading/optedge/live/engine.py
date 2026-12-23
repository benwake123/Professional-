"""Turns a live option chain into numbers a person can use: which contracts match the rule, what the
trade costs, how likely it is to make money, and what it would be worth in a week.

The forecast is the research engine unchanged: every market day since 1990 is weighted by how much
it looked like today, its next five sessions are replayed at today's volatility, and each leg is
re-priced with Black-Scholes after the measured reaction of the volatility smile.
"""
from __future__ import annotations

import json
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest.costs import DELTA_EDGES, DTE_EDGES
from ..models.analog import STATE, Library, implied_scale, states
from ..models.engine import CAL, NODES, RESP_T, _value, binning, evaluate, moved_smile, response
from ..models.score import node_probs
from ..models.smiles import SLOTS, fit_all
from ..pricing.black_scholes import greeks, implied_vol
from .quotes import ChainSnapshot

MODELS = Path(__file__).resolve().parents[1] / "models"
EPOCH = date(1970, 1, 1)
FEE = .0005                             # $0.05 per contract, per share
HOLD = 5
TRADED = 2                              # maturity slot of the traded expiry


def smile_vol(z: np.ndarray, k: np.ndarray, T: float) -> np.ndarray:
    x = np.clip(np.log(k / z[1]) / (z[2] * np.sqrt(T)), -4, 4)
    return z[2] * np.clip(1 + z[3] * x + z[4] * x * x, .5, 3.0)


class Surface:
    """Implied volatilities and deltas of one ETF's chain on one day."""

    def __init__(self, chain: ChainSnapshot, rate: float):
        d = chain.table
        e = np.array([(x - EPOCH).days for x in d.expiry], np.int64)
        day = np.array([(chain.session - EPOCH).days], np.int64)
        arr = [d[c].to_numpy(float) for c in ("bid", "ask")]
        self.Z = fit_all(e, d.k.to_numpy(float), d.cp.to_numpy(np.int64), arr[0], arr[1], np.zeros(len(d)), np.array([0, len(d)], np.int64), day, np.array([rate]), np.array(SLOTS, np.int64))
        self.chain, self.rate = chain, rate

    @property
    def ok(self) -> bool:
        z = self.Z[0, TRADED]
        return bool(np.isfinite(z[:5]).all() and abs(z[1] / self.chain.spot - 1) < .03 and .03 < z[2] < 2.0)

    @cached_property
    def traded(self) -> pd.DataFrame:
        """Contracts of the traded expiry with implied volatility and Black-Scholes delta from their own mid price."""
        z = self.Z[0, TRADED]; T = z[0]; d = self.chain.table; d = d[d.dte == round(T * 365)].copy()
        disc = np.exp(-self.rate * T)
        d["iv"] = implied_vol(d.mid.to_numpy() / disc, z[1], d.k.to_numpy(), T, 0., 0., d.cp.to_numpy())
        d["delta"] = greeks(z[1], d.k.to_numpy(), T, 0., 0., np.nan_to_num(d.iv.to_numpy(), nan=0.), d.cp.to_numpy())["delta"]
        d.loc[d.iv.isna(), "delta"] = np.nan
        return d

    def pick(self, cp: int, target: float) -> pd.Series | None:
        """The contract nearest the target delta that has a live two-sided quote (same rule as the backtest)."""
        d = self.traded; d = d[(d.cp == cp) & (d.bid > 0) & d.delta.notna()]
        gap = (d.delta.abs() - target).abs()
        return d.loc[gap.idxmin()] if len(d) and gap.min() < .08 else None


class Engine:
    def __init__(self):
        f = np.load(MODELS / "library.npz")
        self.lib = Library(f["dates"], f["X"].astype(float), f["U"].astype(float), f["V"].astype(float), f["mu"], f["sd"])
        self.spreads = {s: np.array(t) for s, t in json.loads((MODELS / "spreads.json").read_text()).items()}
        self.bins = binning(self.lib, HOLD)

    def scenarios(self, sym: str, close: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Probability of each (index move, VIX change) node over the next five sessions, and today's volatility scale."""
        S = states(close[sym], close.VIX).iloc[[-1]]; iv0 = implied_scale(close[sym], close.SPY, close.VIX).iloc[-1]
        day = close.index[-1:].to_numpy().astype("datetime64[D]")
        return node_probs(self.lib, self.bins, S[list(STATE)].to_numpy(), day, "past", 1.0, 30.0), float(iv0)

    def forecast(self, sym: str, surf: Surface, legs: list[dict], entry: float, maxloss: float, close: pd.DataFrame) -> dict:
        """Chance of profit, average result, and the value-in-a-week curve for one trade (per share)."""
        P, iv0 = self.scenarios(sym, close); z = surf.Z[0, TRADED]; T = z[0]; n = len(legs); spot = surf.chain.spot; r = response(sym, HOLD)
        k, off = np.ones((1, 4)), np.zeros((1, 4)); cp, side, qty = (np.zeros((1, 4), np.int64) for _ in range(3))
        for l, g in enumerate(legs):
            k[0, l], cp[0, l], side[0, l], qty[0, l] = g["strike"], g["right"], g["side"], g["qty"]
            off[0, l] = np.clip(g["iv"] - smile_vol(z, np.array([g["strike"]]), T)[0], -.10, .10)
        i0 = np.zeros(1, np.int64); tab = self.spreads[sym]
        o = evaluate(i0, i0 + TRADED, k, cp, side, qty, np.array([n]), off, np.array([entry]), np.array([maxloss]), np.array([spot]), surf.Z, np.array([iv0]), P, NODES, RESP_T, r, float(CAL[HOLD]), HOLD, tab, DELTA_EDGES, DTE_EDGES.astype(float), FEE, .8)[0]
        return {"p_profit": float(o[2]), "expected": float(o[0]), "spread": float(o[1]), "curve": self._curve(P[0], iv0, surf, k[0], cp[0], side[0], qty[0], off[0], n, entry, tab, r), "moves": self._moves(P[0], iv0, spot)}

    def _vix_given_move(self, p: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Average log change of VIX that came with each index move (quadratic fit to the weighted scenarios)."""
        m = (p > 0) & (np.abs(NODES[:, 0]) < 6); A = np.column_stack([np.ones(m.sum()), NODES[m, 0], NODES[m, 0] ** 2]); w = p[m]
        b = np.linalg.solve(A.T @ (A * w[:, None]) + 1e-9 * np.eye(3), A.T @ (w * NODES[m, 1])); return np.clip(b[0] + b[1] * u + b[2] * u * u, -.6, 1.2)

    def _curve(self, p, iv0, surf, k, cp, side, qty, off, n, entry, tab, resp) -> list[list[float]]:
        """[ETF price in five sessions, profit per share] with volatility moving as it usually does for that price move."""
        z = surf.Z[0, TRADED]; T1 = max(z[0] - CAL[HOLD] / 365, 1 / 365); good = np.isfinite(surf.Z[0, :, 2]); base = float(np.interp(T1, surf.Z[0, good, 0], surf.Z[0, good, 2])); sc = iv0 * np.sqrt(HOLD / 252)
        u = np.linspace(-3.5, 3.0, 66); dv = self._vix_given_move(p, u); out = []
        for a, b in zip(u, dv):
            ax, bx, cx = moved_smile(a, b, T1, base, z[3], z[4], RESP_T, resp)
            v = _value(z[1] * (1 + a * sc), ax, bx, cx, T1, surf.chain.spot, k, cp, side, qty, off, n, tab, DELTA_EDGES, DTE_EDGES.astype(float), FEE)
            out.append([round(surf.chain.spot * (1 + a * sc), 2), round(float(entry + v), 4)])
        return out

    @staticmethod
    def _moves(p, iv0, spot) -> dict:
        """Range the ETF lands in 5 sessions later: 5%, 25%, 50%, 75% and 95% points of the scenarios."""
        o = np.argsort(NODES[:, 0], kind="stable"); c = np.cumsum(p[o]); sc = iv0 * np.sqrt(HOLD / 252)
        return {str(q): round(float(spot * (1 + sc * NODES[o, 0][np.searchsorted(c, q / 100 * c[-1])])), 2) for q in (5, 25, 50, 75, 95)}
