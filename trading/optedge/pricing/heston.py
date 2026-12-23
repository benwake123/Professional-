"""Heston (1993) and Bates (1996) pricing by the COS method, plus calibration.

COS: Fang & Oosterlee (2008). Characteristic function uses the numerically stable
"little trap" form (Albrecher et al., 2007). Bates = Heston + lognormal jumps, which
is what lets a stochastic-vol model fit the steep smile of one-week options.

Parameter vector: [v0, kappa, theta, xi, rho, lam, muJ, sigJ]; Heston has lam = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import least_squares

from . import black_scholes as bs


@njit(cache=True)
def _cf(u, T, mu, p):
    """Characteristic function of ln(S_T/S_0) with drift mu = r - q."""
    v0, kappa, theta, xi, rho, lam, muJ, sigJ = p
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    edt = np.exp(-d * T)
    C = kappa * theta / (xi * xi) * ((b - d) * T - 2.0 * np.log((1.0 - g * edt) / (1.0 - g)))
    D = (b - d) / (xi * xi) * (1.0 - edt) / (1.0 - g * edt)
    out = iu * mu * T + C + D * v0
    if lam > 0.0:
        kbar = math.exp(muJ + 0.5 * sigJ * sigJ) - 1.0
        out = out + lam * T * (np.exp(iu * muJ - 0.5 * sigJ * sigJ * u * u) - 1.0 - iu * kbar)
    return np.exp(out)


@njit(cache=True)
def _cumulants(T, mu, p):
    v0, kappa, theta, xi, rho, lam, muJ, sigJ = p
    ek = math.exp(-kappa * T)
    c1 = mu * T + (1 - ek) * (theta - v0) / (2 * kappa) - 0.5 * theta * T
    c2 = (xi * T * kappa * ek * (v0 - theta) * (8 * kappa * rho - 4 * xi)
          + kappa * rho * xi * (1 - ek) * (16 * theta - 8 * v0)
          + 2 * theta * kappa * T * (-4 * kappa * rho * xi + xi * xi + 4 * kappa * kappa)
          + xi * xi * ((theta - 2 * v0) * ek * ek + theta * (6 * ek - 7) + 2 * v0)
          + 8 * kappa * kappa * (v0 - theta) * (1 - ek)) / (8 * kappa ** 3)
    if lam > 0.0:
        kbar = math.exp(muJ + 0.5 * sigJ * sigJ) - 1.0
        c1 += lam * T * (muJ - kbar)
        c2 += lam * T * (muJ * muJ + sigJ * sigJ)
    return c1, abs(c2)


@njit(cache=True)
def cos_prices(S, K, T, r, q, p, is_call, N=256, L=14.0):
    """European prices for one expiry and many strikes."""
    mu = r - q
    c1, c2 = _cumulants(T, mu, p)
    w = L * math.sqrt(c2 + 1e-8)
    if p[5] > 0.0:
        w += 3.0 * (abs(p[6]) + p[7])
    a, b = c1 - w, c1 + w
    bma = b - a
    disc = math.exp(-r * T)
    re, im = np.empty(N), np.empty(N)
    for k in range(N):
        u = k * math.pi / bma
        ph = np.exp(-1j * u * a) * (_cf(u + 0.0j, T, mu, p) if k else 1.0 + 0.0j)
        re[k], im[k] = ph.real, ph.imag
    out = np.empty(K.size)
    for i in range(K.size):
        # Put payoff (bounded, hence stable) in y = ln(S_T/S_0): K - S e^y on y < ln(K/S)
        x = math.log(K[i] / S)
        hi = min(max(x, a), b)
        tot = 0.0
        for k in range(N):
            wk = k * math.pi / bma
            if k == 0:
                chi = math.exp(hi) - math.exp(a)
                psi = hi - a
            else:
                ang = wk * (hi - a)
                ca, sa = math.cos(ang), math.sin(ang)
                chi = (ca * math.exp(hi) - math.exp(a) + wk * sa * math.exp(hi)) / (1.0 + wk * wk)
                psi = sa / wk
            term = re[k] * (K[i] * psi - S * chi)
            tot += 0.5 * term if k == 0 else term
        put = max(2.0 / bma * disc * tot, 0.0)
        out[i] = put + S * math.exp(-q * T) - K[i] * disc if is_call[i] else put
    return out


@dataclass
class Calibration:
    params: np.ndarray
    rmse_iv: float
    n: int
    ok: bool


HESTON_LO = np.array([1e-4, 0.3, 1e-4, 0.05, -0.99])
HESTON_HI = np.array([2.0, 15.0, 1.0, 4.0, 0.2])
JUMP_LO = np.array([0.0, -0.40, 0.005])
JUMP_HI = np.array([8.0, 0.05, 0.25])


def calibrate(S, K, T, r, q, iv, is_call, jumps=True, x0=None, weights=None):
    """Fit to a multi-expiry OTM surface, minimising vega-normalised price errors (~ IV errors)."""
    K, T, iv, is_call = map(np.asarray, (K, T, iv, is_call))
    cp = np.where(is_call, 1.0, -1.0)
    mkt = bs.price(S, K, T, r, q, iv, cp)
    vega = np.maximum(bs.greeks(S, K, T, r, q, iv, cp)["vega"], 1e-3 * S * np.sqrt(T))
    w = np.ones_like(iv) if weights is None else np.asarray(weights)
    w = np.sqrt(w / w.mean())
    exps = [(t, np.where(T == t)[0]) for t in np.unique(T)]

    def full(x):
        return np.concatenate([x, [0.0, 0.0, 0.01]]) if x.size == 5 else x

    def resid(x):
        p = full(x)
        e = np.empty_like(mkt)
        for t, ix in exps:
            e[ix] = (cos_prices(S, K[ix].astype(float), float(t), r, q, p, is_call[ix]) - mkt[ix]) / vega[ix]
        return np.nan_to_num(np.clip(e, -5, 5), nan=5.0) * w

    lo = np.concatenate([HESTON_LO, JUMP_LO]) if jumps else HESTON_LO
    hi = np.concatenate([HESTON_HI, JUMP_HI]) if jumps else HESTON_HI
    if x0 is None:
        v = float(np.median(iv)) ** 2
        x0 = np.array([v, 4.0, max(v, 0.03), 1.0, -0.7] + ([0.6, -0.06, 0.05] if jumps else []))
    x0 = np.clip(x0[: lo.size], lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.05), max_nfev=60, ftol=1e-7, xtol=1e-7)
    e = resid(sol.x) / w
    return Calibration(full(sol.x), float(np.sqrt(np.mean(e ** 2))), int(iv.size), bool(sol.success))
