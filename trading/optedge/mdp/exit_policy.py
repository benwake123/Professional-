"""Optimal exit as a finite-horizon Markov Decision Process, solved by backward induction (fitted Q iteration).

State   : sessions held h, P&L so far, index move since entry, VIX change since entry, today's market state
Action  : exit now, or hold one more session (from day 3 to day 5)
Reward  : change in return on risk
Q_h(hold) is a ridge regression of the value one session later; exit when it is below the value today.
"""
from __future__ import annotations

import numpy as np

FEATURES = ("pnl", "pnl_pos", "pnl_neg", "move", "dvix", "is_panic", "is_dip", "is_up")


def design(pnl, move, dvix, state):
    s = np.asarray(state, dtype=object); p = np.clip(pnl, -1, 3)
    return np.column_stack([np.ones(len(p)), p, np.maximum(p, 0) ** 2, np.minimum(p, 0) ** 2, np.clip(move, -3, 3), np.clip(dvix, -.5, .5), (s == "panic").astype(float), (s == "dip").astype(float), (s == "up").astype(float)])


class ExitMDP:
    def __init__(self, first: int = 3, last: int = 5, ridge: float = 200.0, hurdle: float = 0.0):
        self.first, self.last, self.ridge, self.hurdle, self.coef = first, last, ridge, hurdle, {}

    def fit(self, V: np.ndarray, move: np.ndarray, dvix: np.ndarray, state: np.ndarray):
        """All arrays (n_trades, 7), column h-1 = value after h sessions."""
        nxt = V[:, self.last - 1].copy()
        for h in range(self.last - 1, self.first - 1, -1):
            X = design(V[:, h - 1], move[:, h - 1], dvix[:, h - 1], state[:, h - 1]); gain = nxt - V[:, h - 1]; ok = np.isfinite(X).all(1) & np.isfinite(gain); R = self.ridge * np.eye(X.shape[1]); R[0, 0] = 0
            b = np.linalg.solve(X[ok].T @ X[ok] + R, X[ok].T @ np.clip(gain[ok], -1.5, 1.5)); self.coef[h] = b; hold = X @ b > self.hurdle; nxt = np.where(hold & np.isfinite(gain), nxt, V[:, h - 1])
        return self

    def hold_gain(self, h: int, pnl, move, dvix, state) -> np.ndarray:
        return design(np.atleast_1d(pnl), np.atleast_1d(move), np.atleast_1d(dvix), np.atleast_1d(state)) @ self.coef[h]

    def exit_day(self, V, move, dvix, state) -> np.ndarray:
        out = np.full(len(V), self.last); done = np.zeros(len(V), bool)
        for h in range(self.first, self.last):
            q = ~done & (np.nan_to_num(design(V[:, h - 1], move[:, h - 1], dvix[:, h - 1], state[:, h - 1])) @ self.coef[h] <= self.hurdle); out[q] = h; done |= q
        return out
