"""Expected-value engine: price every candidate trade under state-conditional real-world scenarios.

today's quotes + smile  ->  scenarios for (index return, VIX change) from analogue days
                        ->  Black-Scholes repricing of each leg at the exit date with a moved smile
                        ->  mean, risk, win rate and Kelly growth of the trade after all costs
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit, prange

from ..backtest.costs import DELTA_EDGES, DTE_EDGES
from ..pricing.black_scholes import ncdf
from .analog import Library

GU = np.r_[-8., -6.5, -5.5, -4.75, np.arange(-4.25, 4.26, .25), 5., 6., 8.]   # return nodes, implied-vol units
GV = np.arange(-.6, 1.21, .15)                                               # log VIX change nodes
NODES = np.array([(u, v) for u in GU for v in GV])
RESP_T = np.array([3, 7, 14, 25, 40]) / 365.0
CAL = {1: 1, 2: 3, 3: 4, 4: 6, 5: 7, 6: 8, 7: 10}                            # typical calendar days in h sessions


def response(sym: str, h: int) -> np.ndarray:
    """Measured reaction of vol level, slope and curvature to (VIX change, index return); (tenor, coef). From s49, 2008-2022."""
    d = pd.read_csv(Path(__file__).with_name("vol_response.csv")); hs = np.sort(d.h.unique()); g = d[(d.sym == sym) & (d.h == hs[np.argmin(np.abs(hs - h))])].sort_values("T")
    return g[["a0", "a_v", "a_u", "a_uu", "b0", "b_u", "b_rev", "c0", "c_u", "c_rev", "bbar", "cbar"]].to_numpy()


def binning(L: Library, h: int) -> sp.csr_matrix:
    """Linear (mean-preserving) binning of each historical day's outcome onto the node grid."""
    u, v = np.clip(L.U[:, h - 1], GU[0], GU[-1]), np.clip(L.V[:, h - 1], GV[0], GV[-1]); n = len(u)
    i, j = np.clip(np.searchsorted(GU, u, "right") - 1, 0, len(GU) - 2), np.clip(np.searchsorted(GV, v, "right") - 1, 0, len(GV) - 2)
    a, b = (u - GU[i]) / (GU[i + 1] - GU[i]), (v - GV[j]) / (GV[j + 1] - GV[j]); r = np.arange(n); m = len(GV)
    return sp.csr_matrix((np.r_[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], (np.r_[r, r, r, r], np.r_[i * m + j, (i + 1) * m + j, i * m + j + 1, (i + 1) * m + j + 1])), shape=(n, len(GU) * m))


@njit(cache=True)
def _interp(x, xs, ys, n):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, n):
        if x <= xs[i]:
            w = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] * (1 - w) + ys[i] * w
    return ys[n - 1]


@njit(cache=True)
def smile_iv(k, F, atm, b, c, T, off):
    m = min(max(math.log(k / F) / (atm * math.sqrt(T)), -4.0), 4.0)
    return min(max(atm * min(max(1 + b * m + c * m * m, .5), 3.0) + off, .02), 5.0)


@njit(cache=True)
def _value(Fx, atmx, b, c, T, S, k, cp, side, qty, off, L, tab, dedge, tedge, fee):
    """Liquidation value of the position (per share) after paying the spread and fees."""
    tot = 0.0; jt = 0
    while jt < tedge.size - 2 and T * 365.0 > tedge[jt + 1] + 1e-9:
        jt += 1
    for l in range(L):
        if T <= 1e-6:
            tot += side[l] * qty[l] * max(cp[l] * (Fx - k[l]), 0.0); continue
        sq = smile_iv(k[l], Fx, atmx, b, c, T, off[l]) * math.sqrt(T)
        d1 = math.log(Fx / k[l]) / sq + .5 * sq; nd = ncdf(cp[l] * d1); mid = cp[l] * (Fx * nd - k[l] * ncdf(cp[l] * (d1 - sq))); i = 0
        while i < dedge.size - 2 and nd >= dedge[i + 1]:
            i += 1
        hs = min(.5 * max(tab[i, jt], .01 / 450) * S, .5 * mid); tot += side[l] * qty[l] * (mid - side[l] * hs) - fee * qty[l]
    return tot


@njit(cache=True)
def moved_smile(u, dv, T, base, b, c, rt, rc):
    """Smile (atm, slope, curvature) for remaining life T after an index move u (iv units) and log VIX change dv."""
    q = np.empty(rc.shape[1])
    for j in range(q.size):
        q[j] = _interp(T, rt, rc[:, j], rt.size)
    up = max(u, 0.0)
    return base * math.exp(q[0] + q[1] * dv + q[2] * u + q[3] * min(up * up, 9.0)), b + q[4] + q[5] * u + q[6] * (b - q[10]), c + q[7] + q[8] * u + q[9] * (c - q[11])


@njit(cache=True)
def _kelly(p, r, fmax):
    """argmax_f sum p log(1 + f r) on [0, fmax] by bisection on the derivative."""
    d0 = 0.0
    for i in range(p.size):
        d0 += p[i] * r[i]
    if d0 <= 0:
        return 0.0, 0.0
    lo, hi = 0.0, fmax
    for _ in range(40):
        f = .5 * (lo + hi); d = 0.0
        for i in range(p.size):
            d += p[i] * r[i] / (1 + f * r[i])
        if d > 0:
            lo = f
        else:
            hi = f
    g = 0.0
    for i in range(p.size):
        g += p[i] * math.log(1 + lo * r[i])
    return lo, g


@njit(cache=True, parallel=True)
def evaluate(day, slot, k, cp, side, qty, nl, off, entry, maxloss, spot, Z, iv0, prob, nodes, rt, rc, cal, h, tab, dedge, tedge, fee, fmax):
    """One row per candidate trade -> mean, sd, P(win), Kelly fraction, Kelly growth, 5% quantile proxy (return on risk)."""
    n = day.size; out = np.full((n, 5), np.nan)
    for r in prange(n):
        i, s = day[r], slot[r]
        if not math.isfinite(Z[i, s, 2]) or not math.isfinite(iv0[i]):
            continue
        xs, ys, m = np.empty(5), np.empty(5), 0
        for q in range(5):
            if math.isfinite(Z[i, q, 2]):
                xs[m], ys[m] = Z[i, q, 0], Z[i, q, 2]; m += 1
        T1 = max(Z[i, s, 0] - cal / 365.0, 0.0); base = _interp(T1, xs, ys, m); F, b, c = Z[i, s, 1], Z[i, s, 3], Z[i, s, 4]
        sc = iv0[i] * math.sqrt(h / 252.0); ret = np.empty(nodes.shape[0])
        for j in range(nodes.shape[0]):
            if prob[i, j] <= 0:
                ret[j] = 0.0; continue
            ax, bx, cx = moved_smile(nodes[j, 0], nodes[j, 1], max(T1, 1 / 365), base, b, c, rt, rc)
            x = _value(F * (1 + max(nodes[j, 0] * sc, -.6)), ax, bx, cx, T1, spot[r], k[r], cp[r], side[r], qty[r], off[r], nl[r], tab, dedge, tedge, fee)
            ret[j] = max((entry[r] + x) / maxloss[r], -1.1)
        mu = 0.0; m2 = 0.0; pw = 0.0
        for j in range(ret.size):
            mu += prob[i, j] * ret[j]; m2 += prob[i, j] * ret[j] ** 2; pw += prob[i, j] * (ret[j] > 0)
        f, g = _kelly(prob[i], ret, fmax); out[r] = np.array([mu, math.sqrt(max(m2 - mu * mu, 0.0)), pw, f, g])
    return out
