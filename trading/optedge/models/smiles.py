"""Per-day, per-expiry volatility smiles in normalised moneyness, plus the forward implied by put-call parity.

iv(K) = a * (1 + b*m + c*m^2),  m = ln(K/F) / (a*sqrt(T)),  fitted to out-of-the-money mid quotes.
Slots: 0 = 2-6 days, 1 = w1, 2 = w2, 3 = m1, 4 = m2 (used as knots of the at-the-money term structure).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ..pricing.black_scholes import implied_vol_one

SLOTS = ((4, 2, 6), (8, 7, 11), (14, 11, 20), (32, 24, 46), (62, 50, 90))


@njit(cache=True)
def _fit(k, cp, bid, ask, delta, a, b, T, r):
    """Return F, atm, b, c, rmse, n. NaN when the expiry is unusable."""
    bad = (math.nan, math.nan, math.nan, math.nan, math.nan, 0)
    nk = 0; F = 0.0; best = np.full(3, 1e18); fw = np.full(3, math.nan)
    # contracts are sorted by strike, put before call at the same strike
    for i in range(a, b - 1):
        if k[i] == k[i + 1] and cp[i] < 0 and cp[i + 1] > 0 and bid[i] > 0 and bid[i + 1] > 0:
            p, c = .5 * (bid[i] + ask[i]), .5 * (bid[i + 1] + ask[i + 1]); gap = abs(c - p); j = int(np.argmax(best))
            if gap < best[j]:
                best[j] = gap; fw[j] = k[i] + math.exp(r * T) * (c - p)
    if not np.isfinite(fw).all():
        return bad
    F = np.median(fw); D = math.exp(-r * T); S = F * D
    ks, iv = np.empty(b - a), np.empty(b - a)
    for i in range(a, b):
        if bid[i] <= 0 or (cp[i] > 0) != (k[i] >= F):
            continue
        v = implied_vol_one(.5 * (bid[i] + ask[i]), S, k[i], T, r, 0.0, int(cp[i]))
        if math.isfinite(v) and .02 < v < 4:
            ks[nk], iv[nk] = math.log(k[i] / F), v; nk += 1
    if nk < 6:
        return bad
    o = np.argsort(np.abs(ks[:nk])); atm = iv[o[:4]].mean(); co = np.zeros(3)
    for _ in range(3):
        A, y = np.zeros((3, 3)), np.zeros(3); n = 0; err = 0.0
        for i in range(nk):
            m = ks[i] / (atm * math.sqrt(T))
            if abs(m) > 2.6:
                continue
            w = math.exp(-.35 * m * m); x = np.array([1.0, m, m * m]); n += 1
            for p in range(3):
                y[p] += w * x[p] * iv[i]
                for q in range(3):
                    A[p, q] += w * x[p] * x[q]
        if n < 5:
            return bad
        for p in range(3):
            A[p, p] += 1e-6
        co = np.linalg.solve(A, y); atm = min(max(co[0], .02), 4.0)
    e2, n = 0.0, 0
    for i in range(nk):
        m = ks[i] / (atm * math.sqrt(T))
        if abs(m) <= 2.0:
            e2 += (co[0] + co[1] * m + co[2] * m * m - iv[i]) ** 2; n += 1
    return F, atm, co[1] / atm, co[2] / atm, math.sqrt(e2 / max(n, 1)), n


@njit(cache=True, parallel=True)
def fit_all(e, k, cp, bid, ask, delta, start, days, rate, slots):
    n = days.size; out = np.full((n, slots.shape[0], 7), np.nan)      # T, F, atm, b, c, rmse, n
    for i in prange(n):
        s0, s1 = start[i], start[i + 1]
        for s in range(slots.shape[0]):
            bi, bj, bd = -1, -1, 1 << 30; j = s0
            while j < s1:
                q = j
                while q < s1 and e[q] == e[j]:
                    q += 1
                dte = e[j] - days[i]
                if slots[s, 1] <= dte <= slots[s, 2] and q - j >= 10 and abs(dte - slots[s, 0]) < bd:
                    bd, bi, bj = abs(dte - slots[s, 0]), j, q
                j = q
            if bi >= 0:
                T = (e[bi] - days[i]) / 365.0; r = _fit(k, cp, bid, ask, delta, bi, bj, T, rate[i])
                if math.isfinite(r[0]):
                    out[i, s, 0] = T; out[i, s, 1:] = np.array([r[0], r[1], r[2], r[3], r[4], float(r[5])])
    return out


def fit_smiles(ch, rate) -> np.ndarray:
    c = ch.c
    return fit_all(c["e"].astype(np.int64), c["k"].astype(float), c["cp"].astype(np.int64), c["bid"].astype(float), c["ask"].astype(float), c["delta"].astype(float),
                   ch.start.astype(np.int64), ch.days.astype(np.int64), np.asarray(rate, float), np.array(SLOTS, np.int64))
