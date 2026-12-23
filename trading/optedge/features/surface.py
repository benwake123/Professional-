"""Daily volatility-surface and option-flow features from a chain."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from ..data.chains import Chain


@njit(cache=True)
def _interp(x, y, x0):
    """Linear interpolation on unsorted points; NaN if x0 is not bracketed."""
    lo, hi, yl, yh = -1e18, 1e18, np.nan, np.nan
    for i in range(x.size):
        if x[i] <= x0 and x[i] > lo:
            lo, yl = x[i], y[i]
        if x[i] >= x0 and x[i] < hi:
            hi, yh = x[i], y[i]
    if not (np.isfinite(yl) and np.isfinite(yh)):
        return np.nan
    return yl if hi == lo else yl + (yh - yl) * (x0 - lo) / (hi - lo)


@njit(cache=True)
def _expiry_ivs(d, e, k, cp, bid, ask, iv, delta, start, maxexp=40):
    """Per day and expiry: [dte, atm iv, 25d put iv, 25d call iv, 10d put iv]."""
    n = start.size - 1
    out = np.full((n, maxexp, 5), np.nan)
    for t in range(n):
        a, b = start[t], start[t + 1]
        m, i = 0, a
        while i < b and m < maxexp:
            j = i
            while j < b and e[j] == e[i]:
                j += 1
            dte = e[i] - d[i]
            if dte >= 3:
                x, y, c = np.empty(j - i), np.empty(j - i), 0
                for q in range(i, j):
                    # OTM quotes only, on a common call-delta axis
                    if bid[q] <= 0 or not (0.02 < iv[q] < 4.0) or (ask[q] - bid[q]) > 0.6 * (ask[q] + bid[q]) * 0.5 + 0.05:
                        continue
                    if cp[q] > 0 and 0.03 < delta[q] <= 0.5:
                        x[c], y[c] = delta[q], iv[q]; c += 1
                    elif cp[q] < 0 and -0.5 < delta[q] < -0.03:
                        x[c], y[c] = 1.0 + delta[q], iv[q]; c += 1
                if c >= 4:
                    X, Y = x[:c], y[:c]
                    out[t, m, 0] = dte
                    out[t, m, 1] = _interp(X, Y, 0.5)
                    out[t, m, 2] = _interp(X, Y, 0.75)
                    out[t, m, 3] = _interp(X, Y, 0.25)
                    out[t, m, 4] = _interp(X, Y, 0.90)
                    m += 1
            i = j
    return out


@njit(cache=True)
def _flow(d, e, k, cp, gamma, delta, vol, oi, start, spot):
    """Put/call volume and OI ratios, dealer gamma (calls +, puts -) in % of spot-dollar terms."""
    n = start.size - 1
    out = np.full((n, 5), np.nan)
    for t in range(n):
        cv = pv = co = po = g = ga = 0.0
        S = spot[t]
        for i in range(start[t], start[t + 1]):
            if e[i] - d[i] > 60:
                continue
            if cp[i] > 0:
                cv += vol[i]; co += oi[i]
            else:
                pv += vol[i]; po += oi[i]
            x = gamma[i] * oi[i] * S * S * 0.01 * 100
            g += x * cp[i]; ga += x
        out[t, 0] = pv / cv if cv > 0 else np.nan
        out[t, 1] = po / co if co > 0 else np.nan
        out[t, 2] = g / ga if ga > 0 else np.nan
        out[t, 3] = cv + pv
        out[t, 4] = g
    return out


def surface_features(ch: Chain, spot: pd.Series) -> pd.DataFrame:
    c = {n: ch.c[n].astype(np.float64) for n in ("k", "bid", "ask", "iv", "delta", "gamma", "vol", "oi")}
    d, e, cp = (ch.c[n].astype(np.int64) for n in ("d", "e", "cp"))
    X = _expiry_ivs(d, e, c["k"], cp, c["bid"], c["ask"], c["iv"], c["delta"], ch.start)
    F = {}
    for ten in (9, 30, 60):
        for j, nm in ((1, "atm"), (2, "p25"), (3, "c25"), (4, "p10")):
            F[f"{nm}_{ten}"] = np.array([_const_mat(X[t, :, 0], X[t, :, j], ten) for t in range(X.shape[0])])
    f = pd.DataFrame(F, index=ch.dates)
    sp = spot.reindex(ch.dates).to_numpy(float)
    fl = _flow(d, e, c["k"], cp, c["gamma"], c["delta"], c["vol"], c["oi"], ch.start, sp)
    f["pc_vol"], f["pc_oi"], f["gex"], f["opt_vol"], f["gex_usd"] = fl.T
    f["skew_30"] = (f.p25_30 - f.c25_30) / f.atm_30
    f["skew_9"] = (f.p25_9 - f.c25_9) / f.atm_9
    f["tail_30"] = (f.p10_30 - f.p25_30) / f.atm_30
    f["slope_9_30"] = f.atm_9 / f.atm_30
    f["slope_30_60"] = f.atm_30 / f.atm_60
    return f


def _const_mat(dte, iv, ten):
    """Interpolate total variance to a constant maturity; flat vol outside the quoted range."""
    ok = np.isfinite(dte) & np.isfinite(iv)
    if not ok.any():
        return np.nan
    x, w = dte[ok], iv[ok] ** 2 * dte[ok]
    if ten <= x[0]:
        return iv[ok][0] if x[0] - ten <= 15 else np.nan
    if ten >= x[-1]:
        return iv[ok][-1] if ten - x[-1] <= 25 else np.nan
    return float(np.sqrt(np.interp(ten, x, w) / ten))
