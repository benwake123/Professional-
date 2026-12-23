"""GJR-GARCH(1,1) by maximum likelihood, with variance targeting."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit(cache=True)
def _filter(e, omega, alpha, gamma, beta, h0):
    h = np.empty(e.size + 1)
    h[0] = h0
    for t in range(e.size):
        h[t + 1] = omega + (alpha + (gamma if e[t] < 0 else 0.0)) * e[t] * e[t] + beta * h[t]
    return h


@njit(cache=True)
def _nll_t(e, omega, alpha, gamma, beta, nu, h0):
    """Negative log-likelihood with standardised Student-t shocks."""
    h, ll = h0, 0.0
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    for t in range(e.size):
        ll += c - 0.5 * math.log(h) - (nu + 1) / 2 * math.log(1 + e[t] * e[t] / (h * (nu - 2)))
        h = omega + (alpha + (gamma if e[t] < 0 else 0.0)) * e[t] * e[t] + beta * h
    return -ll


@dataclass
class Gjr:
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    uncond: float

    @property
    def persistence(self):
        return self.alpha + 0.5 * self.gamma + self.beta

    def filter(self, r):
        """h[t] is the variance forecast for day t given data to t-1; h[-1] is the next day's."""
        return _filter(np.asarray(r, float) - self.mu, self.omega, self.alpha, self.gamma, self.beta, self.uncond)

    def forecast_total(self, h_next, days):
        """Expected summed variance over the next `days` days."""
        p, u = self.persistence, self.uncond
        k = np.arange(days)
        return float(np.sum(u + (h_next - u) * p ** k))


def fit(r) -> Gjr:
    r = np.asarray(r, float)
    mu = r.mean()
    e = r - mu
    var = float(e.var())

    def unpack(x):
        a, g, b = np.exp(x[0]), np.exp(x[1]), 1 / (1 + np.exp(-x[2]))
        return a, g, b, 2.05 + np.exp(x[3])

    def obj(x):
        a, g, b, nu = unpack(x)
        pers = a + 0.5 * g + b
        if pers >= 0.9995 or nu > 200:
            return 1e10
        v = _nll_t(e, var * (1 - pers), a, g, b, nu, var)
        return v if np.isfinite(v) else 1e10

    best = min((minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-4, fatol=1e-3))
                for x0 in ([-3.5, -2.0, 2.0, 1.5], [-2.8, -2.8, 1.5, 1.2])), key=lambda s: s.fun)
    a, g, b, nu = unpack(best.x)
    return Gjr(mu, var * (1 - a - 0.5 * g - b), a, g, b, nu, var)
