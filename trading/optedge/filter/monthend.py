"""What long Treasury bonds did around the ends of past months: the odds of the challenger's two bond trades, and the average path for its page.

A bond call is replayed from the same distance to the end of every past month, a bond put from the same day after it, and only after months in which stocks were ahead of bonds.
Moves are scaled to how much bonds swing now, and the option is re-priced at its own quoted volatility. The strategy's target, stop and time limit decide how each replay ends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..pricing.black_scholes import price
from ..rules import BOND_PUTS
from .lookalike import FEE, Trade, finish

SWINGS = 63                                 # sessions over which the size of the swings is measured


def ends(close: pd.Series) -> np.ndarray:
    """Rows of the last session of every finished month."""
    m = close.index.to_period("M"); return np.flatnonzero(m[1:] != m[:-1])


def forecast(close: pd.Series, leads: pd.Series, rate: float, spot: float, tr: Trade, grid: int = 41) -> dict:
    """Odds and paths of one bond trade from today on, in the format of lookalike.forecast."""
    c = np.log(close.to_numpy(float)); H = len(tr.left); g = tr.legs[0]; put = g["right"] < 0; e = ends(close); e = e[leads.reindex(close.index[e]).fillna(-1).to_numpy() > 0] if put else e; j = e + BOND_PUTS.sessions - H if put else e - H
    swing = pd.Series(np.diff(c, prepend=c[0])).rolling(SWINGS).std().to_numpy(); j = j[(j >= SWINGS) & (j + H < len(c) - 1)]; k = np.clip(swing[-1] / swing[j], .4, 2.5); X = spot * np.exp(k[:, None] * (c[j[:, None] + np.arange(1, H + 1)] - c[j][:, None]))
    iv = g["iv"] if np.isfinite(g.get("iv", np.nan)) else max(swing[-1] * 252 ** .5, .05); half = .5 * (g["ask"] - g["bid"]); value = lambda S, days: tr.entry + np.maximum(price(S, g["strike"], np.maximum(days, 0) / 365, rate, 0., iv, g["right"]) - half, 0.) - FEE
    V = value(X, np.asarray(tr.left, float)); out, end, res = finish(V, tr.unit, tr.target, tr.stop, H); share = np.where(np.arange(1, H + 1) >= end[:, None], res[:, None], V / tr.unit); wide = 3 * float(np.sqrt((np.log(X[:, -1] / spot) ** 2).mean())); x = spot * np.exp(np.linspace(-wide, wide, grid))
    return {"days": len(j), "since": str(close.index[j[0]].date()), "p_target": float((out == 1).mean()), "p_stop": float((out == -1).mean()), "p_time": float((out == 0).mean()), "p_win": float((res > 0).mean()), "expected": float(res.mean()), "held": float(end.mean()), "fan": np.quantile(share, (.05, .25, .5, .75, .95), axis=0).T.round(4).tolist(), "spot": float(spot), "now": tr.now, "target": tr.target, "stop": tr.stop,
            "grid": {"price": x.round(2).tolist(), "value": np.round(np.stack([value(x, d) / tr.unit for d in (g["days"], *tr.left)]), 4).tolist()}, "paths": [{"day": str(close.index[a].date()), "price": X[i, : end[i]].round(2).tolist(), "value": np.round(V[i, : end[i]] / tr.unit, 4).tolist(), "end": int(end[i]), "out": int(out[i]), "result": round(float(res[i]), 4)} for i, a in enumerate(j)]}


def picture(close: pd.Series, leads: pd.Series, span: int = 6) -> dict:
    """Average path of the bond ETF around the last close of the month, in percent of that close, for months in which stocks were ahead of bonds and for the others."""
    c = close.to_numpy(float); e = ends(close); e = e[(e >= span) & (e + span < len(c))]; P = 100 * (c[e[:, None] + np.arange(-span, span + 1)] / c[e][:, None] - 1); up = leads.reindex(close.index[e]).to_numpy(); mean = lambda k: P[k].mean(0).round(3).tolist(); return {"days": list(range(-span, span + 1)), "ahead": mean(up > 0), "behind": mean(up <= 0), "n": [int((up > 0).sum()), int((up <= 0).sum())], "since": int(close.index[e[0]].year)}
