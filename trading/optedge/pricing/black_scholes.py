"""Black-Scholes-Merton prices, greeks and implied volatility (numba, vectorised).

Conventions: cp = +1 call / -1 put, T in years, continuous r and q, theta per
calendar day, vega per 1.00 change in vol.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


@njit(cache=True)
def ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / SQRT2)


@njit(cache=True)
def npdf(x: float) -> float:
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


@njit(cache=True)
def price_one(S, K, T, r, q, sig, cp):
    if T <= 0.0 or sig <= 0.0:
        fwd = S * math.exp(-q * max(T, 0.0)) - K * math.exp(-r * max(T, 0.0))
        return max(cp * fwd, 0.0)
    st = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / st
    d2 = d1 - st
    return cp * (S * math.exp(-q * T) * ncdf(cp * d1) - K * math.exp(-r * T) * ncdf(cp * d2))


@njit(cache=True)
def greeks_one(S, K, T, r, q, sig, cp):
    """Return (delta, gamma, vega, theta_per_calendar_day)."""
    if T <= 0.0 or sig <= 0.0:
        itm = cp * (S - K) > 0
        return (float(cp) if itm else 0.0), 0.0, 0.0, 0.0
    sq = math.sqrt(T)
    st = sig * sq
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / st
    d2 = d1 - st
    eq, er = math.exp(-q * T), math.exp(-r * T)
    delta = cp * eq * ncdf(cp * d1)
    gamma = eq * npdf(d1) / (S * st)
    vega = S * eq * npdf(d1) * sq
    theta = (-S * eq * npdf(d1) * sig / (2 * sq)
             - cp * r * K * er * ncdf(cp * d2)
             + cp * q * S * eq * ncdf(cp * d1)) / 365.0
    return delta, gamma, vega, theta


@njit(cache=True)
def implied_vol_one(price, S, K, T, r, q, cp, lo=1e-4, hi=8.0):
    """Safeguarded Newton (bisection fallback). NaN outside no-arbitrage bounds."""
    if not (T > 0.0 and price > 0.0 and S > 0.0 and K > 0.0):
        return math.nan
    intrinsic = max(cp * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    upper = S * math.exp(-q * T) if cp > 0 else K * math.exp(-r * T)
    if price <= intrinsic + 1e-10 or price >= upper:
        return math.nan
    a, b = lo, hi
    if price_one(S, K, T, r, q, b, cp) < price:
        return math.nan
    sig = min(max(math.sqrt(2.0 * abs(math.log(S / K) + (r - q) * T) / T), 0.1), 2.0)
    for _ in range(100):
        diff = price_one(S, K, T, r, q, sig, cp) - price
        if abs(diff) < 1e-10 * max(1.0, price):
            return sig
        if diff > 0:
            b = sig
        else:
            a = sig
        d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
        vega = S * math.exp(-q * T) * npdf(d1) * math.sqrt(T)
        nxt = sig - diff / vega if vega > 1e-12 else -1.0
        sig = nxt if a < nxt < b else 0.5 * (a + b)
        if b - a < 1e-12:
            return sig
    return sig


@njit(parallel=True, cache=True)
def _price(S, K, T, r, q, sig, cp):
    out = np.empty(S.size)
    for i in prange(S.size):
        out[i] = price_one(S[i], K[i], T[i], r[i], q[i], sig[i], cp[i])
    return out


@njit(parallel=True, cache=True)
def _greeks(S, K, T, r, q, sig, cp):
    out = np.empty((S.size, 4))
    for i in prange(S.size):
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = greeks_one(S[i], K[i], T[i], r[i], q[i], sig[i], cp[i])
    return out


@njit(parallel=True, cache=True)
def _iv(P, S, K, T, r, q, cp):
    out = np.empty(P.size)
    for i in prange(P.size):
        out[i] = implied_vol_one(P[i], S[i], K[i], T[i], r[i], q[i], cp[i])
    return out


def _bc(*xs):
    arrs = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in xs])
    return arrs[0].shape, [np.ascontiguousarray(a).ravel() for a in arrs]


def price(S, K, T, r, q, sig, cp):
    shape, a = _bc(S, K, T, r, q, sig, cp)
    return _price(*a).reshape(shape)


def greeks(S, K, T, r, q, sig, cp):
    """dict of delta, gamma, vega, theta arrays."""
    shape, a = _bc(S, K, T, r, q, sig, cp)
    g = _greeks(*a)
    return {k: g[:, i].reshape(shape) for i, k in enumerate(("delta", "gamma", "vega", "theta"))}


def implied_vol(P, S, K, T, r, q, cp):
    shape, a = _bc(P, S, K, T, r, q, cp)
    return _iv(*a).reshape(shape)


@njit(cache=True)
def american_binomial(S, K, T, r, q, sig, cp, n=201):
    """Leisen-Reimer tree for American exercise (SPY/QQQ/IWM and stock options)."""
    if T <= 0 or sig <= 0:
        return max(cp * (S - K), 0.0)
    if n % 2 == 0:
        n += 1
    dt = T / n
    st = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / st
    d2 = d1 - st

    def pp(z):
        t = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
        return 0.5 + math.copysign(1.0, z) * math.sqrt(max(0.25 - 0.25 * math.exp(-t * t * (n + 1.0 / 6.0)), 0.0))

    p = pp(d2)
    ps = pp(d1)
    growth = math.exp((r - q) * dt)
    disc = math.exp(-r * dt)
    u = growth * ps / p
    d = (growth - p * u) / (1.0 - p)
    v = np.empty(n + 1)
    for j in range(n + 1):
        v[j] = max(cp * (S * u ** j * d ** (n - j) - K), 0.0)
    for i in range(n - 1, -1, -1):
        for j in range(i + 1):
            cont = disc * (p * v[j + 1] + (1.0 - p) * v[j])
            v[j] = max(cont, cp * (S * u ** j * d ** (i - j) - K))
    return v[0]
