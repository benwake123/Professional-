"""Path simulation under risk-neutral and real-world dynamics.

* heston_paths  - Andersen (2008) QE scheme, optional Bates jumps
* fhs_paths     - GJR-GARCH filtered historical simulation: real-world paths driven by the
                  market's own standardised shocks, so fat tails and skew are kept
* bootstrap_*   - stationary block bootstrap (Politis & Romano, 1994) for equity curves
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def heston_paths(S0, p, r, q, T, steps, n, seed=0):
    """Terminal-and-intermediate spot paths, shape (n, steps + 1)."""
    v0, kappa, theta, xi, rho, lam, muJ, sigJ = p
    dt = T / steps
    ek = math.exp(-kappa * dt)
    kbar = math.exp(muJ + 0.5 * sigJ * sigJ) - 1.0
    K0 = -rho * kappa * theta * dt / xi
    K1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi
    K2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi
    K3 = 0.5 * dt * (1.0 - rho * rho)
    out = np.empty((n, steps + 1))
    for i in prange(n):
        np.random.seed(seed * 1_000_003 + i)
        x, v = math.log(S0), v0
        out[i, 0] = S0
        for t in range(steps):
            m = theta + (v - theta) * ek
            s2 = v * xi * xi * ek * (1 - ek) / kappa + theta * xi * xi * (1 - ek) ** 2 / (2 * kappa)
            psi = s2 / (m * m)
            if psi <= 1.5:
                b2 = 2 / psi - 1 + math.sqrt(2 / psi) * math.sqrt(2 / psi - 1)
                a = m / (1 + b2)
                vn = a * (math.sqrt(b2) + np.random.standard_normal()) ** 2
            else:
                pr = (psi - 1) / (psi + 1)
                beta = (1 - pr) / m
                u = np.random.random()
                vn = 0.0 if u <= pr else math.log((1 - pr) / (1 - u)) / beta
            x += (r - q - lam * kbar) * dt + K0 + K1 * v + K2 * vn + math.sqrt(max(K3 * (v + vn), 0.0)) * np.random.standard_normal()
            if lam > 0.0:
                nj = np.random.poisson(lam * dt)
                if nj:
                    x += muJ * nj + sigJ * math.sqrt(nj) * np.random.standard_normal()
            v = vn
            out[i, t + 1] = math.exp(x)
    return out


@njit(parallel=True, cache=True)
def fhs_paths(S0, h0, mu, omega, alpha, gamma, beta, z, steps, n, seed=0):
    """GJR-GARCH(1,1): h' = omega + (alpha + gamma*1[e<0]) e^2 + beta h, shocks drawn from z."""
    out = np.empty((n, steps + 1))
    m = z.size
    for i in prange(n):
        np.random.seed(seed * 1_000_003 + i)
        x, h = math.log(S0), h0
        out[i, 0] = S0
        for t in range(steps):
            e = math.sqrt(h) * z[np.random.randint(0, m)]
            x += mu + e
            h = omega + (alpha + (gamma if e < 0 else 0.0)) * e * e + beta * h
            out[i, t + 1] = math.exp(x)
    return out


@njit(parallel=True, cache=True)
def bootstrap_paths(ret, horizon, n, mean_block, seed=0):
    """Resampled return paths (n, horizon); random block lengths keep volatility clustering."""
    out = np.empty((n, horizon))
    m = ret.size
    pnew = 1.0 / mean_block
    for i in prange(n):
        np.random.seed(seed * 1_000_003 + i)
        j = np.random.randint(0, m)
        for t in range(horizon):
            out[i, t] = ret[j]
            j = np.random.randint(0, m) if np.random.random() < pnew else (j + 1) % m
    return out


@njit(parallel=True, cache=True)
def path_stats(R):
    """Terminal wealth multiple and max drawdown of each simple-return path."""
    n, T = R.shape
    w, dd = np.empty(n), np.empty(n)
    for i in prange(n):
        eq = pk = 1.0
        worst = 0.0
        for t in range(T):
            eq *= max(1.0 + R[i, t], 0.0)
            pk = max(pk, eq)
            worst = min(worst, eq / pk - 1.0)
        w[i], dd[i] = eq, worst
    return w, dd
