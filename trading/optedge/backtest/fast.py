"""Model-quote engine: any option structure, any day since 1990, valued at the open, low, high and close of each later session.

The option archive starts in 2011 and holds one quote a day, so it cannot say what a stop-loss or a take-profit order would have
done, nor how a trade behaved in 2000-2002 or 2008. This engine turns the index price and its volatility index into option quotes
with a smile model fitted to the real quotes of 2011-2022 (s108) and charges today's bid-ask spreads.

Intraday points pair the session low of the index with the session high of the VIX and vice versa. When a stop and a target could both
have been hit on the same day, the stop is assumed to have come first. A gap through the stop is filled at the gap, not at the stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit, prange

from .costs import DELTA_EDGES, DTE_EDGES

OPEN, LOW, HIGH, CLOSE = range(4)
KNOTS = (1., 2., 4., 7., 9., 11., 14., 21., 30., 45.)              # days to expiry at which model prices are pinned to the average real price (s111)
# Time value still to be lost at each point, in calendar-day equivalents of a closing quote, and the share of the day's VIX extreme that
# goes with the index extreme. Calibrated on traded prices of listed SPY and QQQ options (s103): without this an opening quote looks a day
# more decayed than it is, which makes every short-premium trade with an intraday target look brilliant.
AHEAD = (.7, .35, .35, 0.)
VIX_AT_LOW, VIX_AT_HIGH = .75, .60
THROUGH = .01                                                      # a target only counts as filled when the bid goes 1% of the premium beyond it


@njit(cache=True)
def _n(x): return .5 * math.erfc(-x / 1.4142135623730951)


@njit(cache=True)
def _ninv(p):
    """Acklam's inverse normal, accurate to 1e-9."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < .02425:
        q = math.sqrt(-2 * math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - .02425: return -_ninv(1 - p)
    q = p - .5; r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


@njit(cache=True)
def _smile(co, lv, ht, gap, fh, sk, tr, T):
    """At-the-money volatility, slope and wing strength for one day and expiry. co: row 0 log atm, 1 slope, 2 wings, 3 = [bend, width, -, -, dividend yield], 4-6 = corrections by expiry."""
    t = math.log(max(T, 1 / 365) * 365 / 14); z = lv - 3; f = (1., lv, ht, t, ht * t, z * t, ht * ht, z * z, gap, gap * t, t * t, fh, fh * t, sk, sk * t, tr, tr * t); a = b = c = 0.
    for j in range(17): a += co[0, j] * f[j]; b += co[1, j] * f[j]; c += co[2, j] * f[j]
    return math.exp(a), b, c


@njit(cache=True)
def _pin(co, T):
    """Level and slope corrections for this expiry. Real volatilities follow trading days, not calendar days, so they jump between Monday's 4-day and Friday's 7-day options."""
    d = T * 365; k = len(KNOTS)
    if d <= KNOTS[0]: return co[4, 0], co[5, 0], co[6, 0]
    if d >= KNOTS[k - 1]: return co[4, k - 1], co[5, k - 1], co[6, k - 1]
    j = 0
    while d > KNOTS[j + 1]: j += 1
    u = (d - KNOTS[j]) / (KNOTS[j + 1] - KNOTS[j]); return co[4, j] * (1 - u) + co[4, j + 1] * u, co[5, j] * (1 - u) + co[5, j + 1] * u, co[6, j] * (1 - u) + co[6, j + 1] * u


@njit(cache=True)
def _iv(K, F, T, atm, b, c, co):
    """Volatility of one strike: straight wings joined by one bend (SVI shape), fitted to real quotes from 5.5 deviations below to 3.5 above."""
    x = math.log(K / F) / (atm * math.sqrt(T)); x = min(max(x, -6.), 4.); m, w = co[3, 0], co[3, 1]; lev, up, dn = _pin(co, T)
    return atm * math.exp(lev + (up * min(x, 1.5) if x > 0 else dn * max(x, -2.5))) * min(max(1 + b * x + c * (math.sqrt((x - m) ** 2 + w * w) - math.sqrt(m * m + w * w)), .5), 3.5)


@njit(cache=True)
def _leg(S, K, T, r, atm, b, c, co, cp, sp, de, te):
    """(mid, half-spread) of one contract."""
    F = S * math.exp((r - co[3, 4]) * T); iv = _iv(K, F, T, atm, b, c, co); s = iv * math.sqrt(T); d1 = (math.log(F / K) + .5 * s * s) / s
    mid = math.exp(-r * T) * cp * (F * _n(cp * d1) - K * _n(cp * (d1 - s))); mid = max(mid, 1e-4); ad = _n(d1) if cp > 0 else _n(-d1)
    i = 0
    while i < de.size - 2 and ad >= de[i + 1]: i += 1
    j = 0; dte = T * 365
    while j < te.size - 2 and dte > te[j + 1]: j += 1
    return mid, min(.5 * max(sp[i, j], .01 / 450) * S, .5 * mid)


@njit(parallel=True, cache=True)
def _paths(day, P, LV, HT, GAP, M5, SK, TR, r, co, sp, de, te, exp, side, right, target, qty, H, cross, fee):
    n, L = day.size, side.size; V = np.full((n, H, 4), np.nan, np.float32); E = np.full(n, np.nan); ML = np.full(n, np.nan); MG = np.full(n, np.nan); KK = np.full((n, L), np.nan)
    for i in prange(n):
        T = (exp[i] - day[i]) / 365
        if exp[i] < 0 or not (math.isfinite(LV[i, 3]) and math.isfinite(HT[i, 3]) and math.isfinite(GAP[i]) and math.isfinite(M5[i])): continue
        S = P[i, 3]; atm, b, c = _smile(co, LV[i, 3], HT[i, 3], GAP[i], LV[i, 3] - M5[i], SK[i], TR[i], T); F = S * math.exp((r[i] - co[3, 4]) * T); cash = 0.
        for l in range(L):
            d1 = _ninv(target[l]) * right[l]; iv = atm; K = F
            for _ in range(12):
                s = iv * math.sqrt(T); K = F * math.exp(-d1 * s + .5 * s * s); iv = .5 * iv + .5 * _iv(K, F, T, atm, b, c, co)
            KK[i, l] = K; m, hs = _leg(S, K, T, r[i], atm, b, c, co, right[l], sp, de, te); cash -= side[l] * qty[l] * (m + side[l] * cross * hs) + fee * S * qty[l]
        lo, hi = 1e18, -1e18
        for a in range(L + 2):
            x = 0. if a == 0 else (KK[i, a - 1] if a <= L else 10 * S); pay = 0.
            for l in range(L): pay += side[l] * qty[l] * max(right[l] * (x - KK[i, l]), 0.)
            lo, hi = min(lo, pay), max(hi, pay)
        E[i], ML[i], MG[i] = cash, -(cash + lo), cash + hi; done = False; settle = 0.
        for h in range(H):
            j = i + h + 1
            if j >= n: break
            if done: V[i, h, :] = settle; continue
            for p in range(4):
                Tj = (exp[i] - day[j] + AHEAD[p]) / 365; S1 = P[j, p]; tot = 0.
                if Tj <= 0:
                    for l in range(L): tot += side[l] * qty[l] * max(right[l] * (S1 - KK[i, l]), 0.)
                else:
                    if not math.isfinite(LV[j, p]): tot = math.nan
                    else:
                        a1, b1, c1 = _smile(co, LV[j, p], HT[j, p], GAP[j] if p == 3 else GAP[j - 1], LV[j, p] - M5[j], SK[j] if p == 3 else SK[j - 1], TR[j] if p == 3 else TR[j - 1], Tj)
                        for l in range(L): m, hs = _leg(S1, KK[i, l], Tj, r[j], a1, b1, c1, co, right[l], sp, de, te); tot += side[l] * qty[l] * (m - side[l] * cross * hs) - fee * S1 * qty[l]
                V[i, h, p] = cash + tot
            if exp[i] - day[j] <= 0: done = True; settle = V[i, h, 3]
    return V, E, ML, MG, KK


@njit(parallel=True, cache=True)
def barriers(V, unit, tp, sl, tmax, hmin, slip, eod):
    """Exit each trade at a target, a stop or a time limit. V in dollars, unit = dollars per 1.0 of tp/sl. Returns P&L in dollars and sessions held.
    eod[g] = 1 looks at prices only at the close (what end-of-day quotes can verify); 0 also acts at the open and inside the session."""
    n, H, _ = V.shape; G = tp.size; R = np.full((n, G), np.nan, np.float32); X = np.zeros((n, G), np.int8)
    for i in prange(n):
        u = unit[i]
        if not (u > 0) or not math.isfinite(V[i, 0, 3]): continue
        for g in range(G):
            top, stop = tp[g] * u, -sl[g] * u; out = math.nan; hx = 0
            for h in range(min(tmax[g], H)):
                o, a, b, c = V[i, h, 0], V[i, h, 1], V[i, h, 2], V[i, h, 3]
                if not math.isfinite(c): break
                if eod[g]:
                    if c <= stop or (h + 1 >= hmin[g] and c >= top) or h + 1 == tmax[g] or h + 1 == H: out = c; hx = h + 1; break
                    continue
                lo, hi = min(a, b), max(a, b)
                if o <= stop: out = o - slip * u; hx = h + 1; break
                if h + 1 >= hmin[g] and o >= top: out = o; hx = h + 1; break
                if lo <= stop: out = stop - slip * u; hx = h + 1; break
                if h + 1 >= hmin[g] and hi >= top + THROUGH * u: out = top; hx = h + 1; break
                if h + 1 == tmax[g] or h + 1 == H: out = c; hx = h + 1
            R[i, g] = out; X[i, g] = hx
    return R, X


@dataclass
class Tape:
    """Everything the engine needs about one ETF, one row per session."""
    sym: str
    dates: pd.DatetimeIndex
    P: np.ndarray           # open, low, high, close
    LV: np.ndarray          # log of the volatility index at the same four points (low index = high volatility)
    HT: np.ndarray          # log VIX / its 63-day mean
    GAP: np.ndarray         # log of recent realised volatility over the volatility index
    M5: np.ndarray          # average log volatility index of the five sessions before today: how sudden is the move?
    SK: np.ndarray          # (CBOE SKEW index, 10-day mean, minus 120) / 10: how much of the VIX is crash insurance rather than ordinary options
    TR: np.ndarray          # distance from the 200-day average in deviations
    r: np.ndarray
    co: np.ndarray          # smile coefficients: atm, slope, wings, [bend, width, dividend yield], corrections by expiry
    sp: np.ndarray          # today's spread table

    def expiry(self, dte: int, lo: int = 5) -> np.ndarray:
        """The Friday nearest to `dte` days ahead, at least `lo` days away."""
        d = (self.dates.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64); fri = (4 - self.dates.weekday.to_numpy()) % 7; w = np.rint((dte - fri) / 7).astype(int); e = fri + 7 * np.maximum(w, 0); return d + np.where(e < lo, e + 7, e)

    def paths(self, legs, dte: int, H: int = 10, cross: float = 1., fee: float = .05 / 100 / 450):
        d = (self.dates.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64); s, r, t, q = (np.array(x) for x in zip(*legs))
        return _paths(d, self.P, self.LV, self.HT, self.GAP, self.M5, self.SK, self.TR, self.r, self.co, self.sp, DELTA_EDGES, DTE_EDGES.astype(float), self.expiry(dte), s.astype(np.float64), r.astype(np.float64), t.astype(np.float64), q.astype(np.float64), H, cross, fee)
