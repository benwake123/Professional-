"""Position sizing as a Markov Decision Process.

Weekly decision. State = (account value, weeks left, market state). Action = risk per full-size trade.
Outcomes: the strategy's own weekly results at 1% risk, resampled from history within each market state,
with the market state following its estimated transition matrix. Solved by backward induction for
  goal   : maximise the probability of reaching a target (for example 2x) by the deadline
  growth : maximise expected log growth (Kelly), optionally with the measured edge cut by `haircut`
"""
from __future__ import annotations

import numpy as np

ACTIONS = np.array([0, .01, .02, .03, .04, .06, .08, .10, .13, .16, .20, .25])


class SizingMDP:
    def __init__(self, g: np.ndarray, s: np.ndarray, haircut: float = 0.0, cap: float = .95):
        """g: weekly account return at 1% risk; s: integer market state at the start of each week."""
        self.k = int(s.max()) + 1; self.G = []; self.P = np.full((self.k, self.k), .5)
        for a, b in zip(s[:-1], s[1:]): self.P[a, b] += 1
        self.P /= self.P.sum(1, keepdims=True)
        for j in range(self.k): x = g[s == j]; self.G.append(np.clip(x - haircut * max(x.mean(), 0), -.0999, None) if len(x) else np.zeros(1))
        self.cap = cap

    def step(self, a: float, j: int) -> np.ndarray:
        """Account multipliers after one week at risk a in market state j."""
        return np.maximum(1 + a / .01 * self.G[j], 1 - self.cap)

    def growth(self) -> np.ndarray:
        """Kelly-optimal risk for each market state."""
        return np.array([ACTIONS[int(np.argmax([np.log(self.step(a, j)).mean() for a in ACTIONS]))] for j in range(self.k)])

    def goal(self, target: float = 2.0, weeks: int = 52, dx: float = .02):
        """Return (policy[week, wealth, state] as risk, value[wealth, state] at the start, wealth grid)."""
        x = np.arange(np.log(.05), np.log(target) + dx, dx); V = np.repeat((x >= np.log(target) - 1e-9)[:, None].astype(float), self.k, 1); pol = np.zeros((weeks, len(x), self.k)); lo = x[0]
        for t in range(weeks - 1, -1, -1):
            EV = V @ self.P.T; new = np.zeros_like(V)                                # EV[i, j] = value at wealth i when the market leaves state j
            for j in range(self.k):
                q = np.stack([np.interp(x[:, None] + np.log(self.step(a, j))[None, :], x, EV[:, j], left=0.0, right=1.0).mean(1) for a in ACTIONS]); b = q.argmax(0); new[:, j] = q[b, np.arange(len(x))]; pol[t, :, j] = ACTIONS[b]
            new[x >= np.log(target) - 1e-9] = 1.0; pol[t, x >= np.log(target) - 1e-9] = 0; V = new
        return pol, V, x


def simulate_goal(m: SizingMDP, pol, x, s0: int = 2, n: int = 40000, seed: int = 0) -> np.ndarray:
    r = np.random.default_rng(seed); w, s = np.zeros(n), np.full(n, s0); T = pol.shape[0]
    for t in range(T):
        i = np.clip(np.rint((w - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1); a = pol[t, i, s]; nxt = s.copy()
        for j in range(m.k):
            q = s == j; c = q.sum()
            if c: w[q] += np.log(np.maximum(1 + a[q] / .01 * r.choice(m.G[j], c), 1 - m.cap)); nxt[q] = r.choice(m.k, c, p=m.P[j])
        s = nxt
    return np.exp(w)
