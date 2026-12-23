"""Calibrate Bates (Heston + jumps) to each day's option surface.

Works in forward space: each expiry's forward comes from put-call parity, so no dividend or
borrow assumption is needed. Prices are normalised by the forward (S = 1, r = q = 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import black_scholes as bs, heston

NAMES = ["v0", "kappa", "theta", "xi", "rho", "lam", "muJ", "sigJ"]


def snapshot(c: dict, s: slice, spot: float, rf: float, dte=(6, 75), max_exp=5, per_exp=12) -> pd.DataFrame | None:
    """OTM quotes for one day in normalised forward space: columns e, T, m (= K/F), iv, call, spr."""
    dd = c["e"][s] - c["d"][s]
    ok = (dd >= dte[0]) & (dd <= dte[1]) & (c["bid"][s] > 0)
    if ok.sum() < 12:
        return None
    q = pd.DataFrame({"e": c["e"][s][ok], "T": dd[ok] / 365.0, "k": c["k"][s][ok], "cp": c["cp"][s][ok].astype(int),
                      "bid": c["bid"][s][ok].astype(float), "ask": c["ask"][s][ok].astype(float)})
    q["mid"] = (q.bid + q.ask) / 2
    out = []
    exps = np.sort(q.e.unique())
    if exps.size > max_exp:
        exps = exps[np.unique(np.linspace(0, exps.size - 1, max_exp).round().astype(int))]
    for e in exps:
        g = q[q.e == e]
        T = g["T"].iloc[0]
        w = g.pivot_table(index="k", columns="cp", values="mid")
        if 1 not in w or -1 not in w:
            continue
        w = w.dropna()
        w = w.iloc[np.argsort(np.abs(w.index.values / spot - 1))[:6]]
        if len(w) < 2:
            continue
        F = float(np.median(w.index.values + np.exp(rf * T) * (w[1] - w[-1])))
        if not .9 < F / spot < 1.1:
            continue
        o = g[((g.cp > 0) & (g.k >= F)) | ((g.cp < 0) & (g.k < F))].copy()
        o["m"], o["px"] = o.k / F, o.mid * np.exp(rf * T) / F
        o["iv"] = bs.implied_vol(o.px.values, 1.0, o.m.values, T, 0.0, 0.0, o.cp.values)
        z = np.log(o.m) / (o.iv * np.sqrt(T))
        o = o[o.iv.between(.02, 4) & (z > -2.6) & (z < 1.9) & ((o.ask - o.bid) / o.mid < .6)]
        if len(o) < 4:
            continue
        if len(o) > per_exp:
            o = o.sort_values("k").iloc[np.unique(np.linspace(0, len(o) - 1, per_exp).round().astype(int))]
        o["F"] = F
        out.append(o)
    return pd.concat(out) if len(out) >= 2 else None


def fit_day(snap: pd.DataFrame, x0=None):
    w = 1.0 / (1.0 + ((snap.ask - snap.bid) / snap.mid).to_numpy() * 5)
    return heston.calibrate(1.0, snap.m.to_numpy(), snap["T"].to_numpy(), 0.0, 0.0, snap.iv.to_numpy(),
                            (snap.cp > 0).to_numpy(), jumps=True, x0=x0, weights=w)


def fit_history(ch, spot: pd.Series, rf: pd.Series, idx) -> pd.DataFrame:
    rows, x0 = [], None
    for i in idx:
        dt = ch.dates[i]
        sn = snapshot(ch.c, ch.day_slice(i), float(spot.get(dt, np.nan)), float(rf[dt])) if dt in spot.index else None
        if sn is None:
            continue
        try:
            f = fit_day(sn, x0)
            if x0 is not None and f.rmse_iv > .02:      # warm start may be stuck after a regime break
                g = fit_day(sn, None)
                f = g if g.rmse_iv < f.rmse_iv else f
        except Exception:
            continue
        x0 = f.params if f.rmse_iv < .03 else None
        rows.append((dt, *f.params, f.rmse_iv, f.n))
    return pd.DataFrame(rows, columns=["date", *NAMES, "rmse", "n"]).set_index("date")
