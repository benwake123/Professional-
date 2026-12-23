"""Causal price features. Row t uses bars up to and including the close of day t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(x: pd.Series, n: int) -> pd.Series:
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 * up / (up + dn).replace(0, np.nan)


def yang_zhang(o, h, l, c, n):
    """Yang-Zhang (2000) range volatility, annualised: far less noisy than close-to-close."""
    co, oc = np.log(o / c.shift(1)), np.log(c / o)
    rs = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    v = co.rolling(n).var() + k * oc.rolling(n).var() + (1 - k) * rs.rolling(n).mean()
    return np.sqrt(v.clip(lower=1e-10) * 252)


def daily_var(o, h, l, c):
    """One-day variance proxy: squared overnight gap + Garman-Klass intraday range."""
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return (np.log(o / c.shift(1)) ** 2 + gk.clip(lower=0)).clip(lower=1e-8)


def price_features(o, h, l, c, adj, v=None) -> pd.DataFrame:
    r = np.log(adj).diff()
    f = pd.DataFrame(index=c.index)
    for n in (1, 2, 3, 5, 10, 21, 63, 126, 252):
        f[f"r{n}"] = r.rolling(n).sum()
    f["mom_12_1"] = f.r252 - f.r21
    vol21 = r.rolling(21).std()
    f["z1"], f["z3"], f["z5"] = r / vol21.shift(1), f.r3 / (vol21.shift(3) * 3 ** .5), f.r5 / (vol21.shift(5) * 5 ** .5)
    for n in (5, 10, 20, 50, 100, 200):
        ma = adj.rolling(n).mean()
        f[f"ma{n}"] = adj / ma - 1
        if n in (20, 50, 200):
            f[f"ma{n}_slope"] = ma / ma.shift(max(n // 10, 5)) - 1
    f["golden"] = (adj.rolling(50).mean() / adj.rolling(200).mean() - 1)
    f["rsi2"], f["rsi5"], f["rsi14"] = rsi(adj, 2), rsi(adj, 5), rsi(adj, 14)
    f["ibs"] = ((c - l) / (h - l).replace(0, np.nan)).clip(0, 1)
    f["ibs3"] = f.ibs.rolling(3).mean()
    f["bb20"] = (adj - adj.rolling(20).mean()) / adj.rolling(20).std()
    f["dd252"] = adj / adj.rolling(252, min_periods=60).max() - 1
    f["dd20"] = adj / adj.rolling(20).max() - 1
    f["up20"] = adj / adj.rolling(20).min() - 1
    f["streak"] = _streak(np.sign(r.to_numpy()))
    f["gap"] = np.log(o / c.shift(1))
    dv = daily_var(o, h, l, c)
    f["rv1"] = np.sqrt(dv * 252)
    for n in (5, 10, 21, 63):
        f[f"rv{n}"] = np.sqrt(dv.rolling(n).mean() * 252)
        if n >= 10:
            f[f"yz{n}"] = yang_zhang(o, h, l, c, n)
    f["cc21"] = vol21 * 252 ** .5
    f["rv_ratio"] = f.rv5 / f.rv63
    if v is not None:
        f["vol_z"] = (np.log(v.replace(0, np.nan)) - np.log(v.replace(0, np.nan)).rolling(63).mean()) / np.log(v.replace(0, np.nan)).rolling(63).std()
    return f


def _streak(s):
    out, run = np.zeros(s.size), 0
    for i, x in enumerate(s):
        run = run + int(x) if x and np.sign(run) == x else int(np.nan_to_num(x))
        out[i] = run
    return out
