"""Assemble the causal feature matrix for the index ETFs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..data import market
from ..vol import har
from .price import daily_var, price_features

SECTORS = ["XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]


def third_friday(ix: pd.DatetimeIndex) -> np.ndarray:
    """Calendar days until the next monthly option expiry."""
    out = []
    for d in ix:
        for k in range(2):
            m = (d + pd.offsets.MonthBegin(k + 1) - pd.offsets.MonthBegin(1)) if k == 0 else (d.replace(day=1) + pd.offsets.MonthBegin(1))
            m = d.replace(day=1) if k == 0 else m
            tf = m + pd.Timedelta(days=(4 - m.weekday()) % 7 + 14)
            if tf >= d:
                break
        out.append((tf - d).days)
    return np.array(out)


def market_features(adj: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Shared state: volatility complex, credit, rates, dollar, breadth, statistical factors."""
    ix = adj.index
    v = V.reindex(ix).ffill(limit=5)
    r = np.log(adj).diff()
    f = pd.DataFrame(index=ix)
    f["vix"] = np.log(v.vix)
    for n in (5, 10, 20):
        f[f"vix_ma{n}"] = np.log(v.vix / v.vix.rolling(n).mean())
    f["vix_pct"] = v.vix.rolling(252).rank(pct=True)
    f["vix_d1"], f["vix_d5"] = np.log(v.vix).diff(), np.log(v.vix).diff(5)
    f["vix_ts"] = np.log(v.vix / v.vix3m)
    f["vix_ts9"] = np.log(v.vix9d / v.vix)
    f["vix_peak"] = np.log(v.vix / v.vix.rolling(10).max())
    f["vvix"], f["vvix_d5"] = np.log(v.vvix), np.log(v.vvix).diff(5)
    f["cskew"] = v["skew"]
    for t in ("TLT", "HYG", "LQD", "GLD", "UUP", "USO", "EEM"):
        f[f"{t.lower()}_5"] = r[t].rolling(5).sum()
    f["credit_5"] = f.hyg_5 - 0.4 * r.IEF.rolling(5).sum()
    f["credit_dd"] = adj.HYG / adj.HYG.rolling(63).max() - 1
    f["breadth50"] = (adj[SECTORS] > adj[SECTORS].rolling(50).mean()).mean(axis=1)
    f["breadth_rsi"] = (r[SECTORS].rolling(5).sum() > 0).mean(axis=1)
    f["disp"] = r[SECTORS].std(axis=1).rolling(5).mean()
    f["eqw"] = (r.RSP - r.SPY).rolling(10).sum()
    f["abs_ratio"], f["pc1_resid"] = _absorption(r[SECTORS + ["SPY", "QQQ", "IWM"]])
    f["dow"] = ix.dayofweek
    f["dom"] = ix.day
    f["opex"] = third_friday(ix)
    return f


def _absorption(R: pd.DataFrame, win=126):
    """Statistical factor model: variance share of the first principal component, and its recent move."""
    X = R.to_numpy()
    a, b = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for t in range(win, len(X)):
        W = X[t - win + 1:t + 1]
        if not np.isfinite(W).all():
            continue
        Z = (W - W.mean(0)) / W.std(0)
        w, V = np.linalg.eigh(Z.T @ Z / win)
        a[t] = w[-1] / w.sum()
        pc = Z @ (V[:, -1] * np.sign(V[:, -1].sum()))
        b[t] = pc[-5:].sum() / (np.std(pc) * 5 ** .5)
    return a, b


def etf_features(unlock: str | None = None) -> pd.DataFrame:
    """Index (date, sym). Every column is known by the close of `date`."""
    B = {k: market.bars(k, unlock) for k in ("open", "high", "low", "close", "adj", "volume")}
    M = market_features(B["adj"], market.cboe(unlock))
    vx = np.exp(M.vix) / 100
    out = []
    for s in config.ETFS:
        a = [B[k][s] for k in ("open", "high", "low", "close", "adj", "volume")]
        f = price_features(*a)
        r, dv = np.log(a[4]).diff(), daily_var(*a[:4])
        f["har"] = har.walk_forward(dv, r, vx)
        p = config.DATA / f"surf_{s}.parquet"
        if p.exists():
            z = pd.read_parquet(p)
            z.loc[z.atm_9 < .05, ["atm_9", "slope_9_30"]] = np.nan
            z.loc[z.atm_30 < .05, ["atm_30", "skew_30", "slope_30_60", "slope_9_30"]] = np.nan
            z["pc_vol5"] = z.pc_vol.rolling(5).mean()
            z["iv_d5"] = np.log(z.atm_30).diff(5)
            z["iv_pct"] = z.atm_30.rolling(252, min_periods=100).rank(pct=True)
            z["skew_d5"] = z.skew_30.diff(5)
            f = f.join(z[["atm_9", "atm_30", "skew_30", "skew_9", "tail_30", "slope_9_30", "slope_30_60", "pc_vol", "pc_vol5",
                          "pc_oi", "gex", "iv_d5", "iv_pct", "skew_d5"]])
            f["vrp"] = np.log(f.atm_30 / f.har)
            f["vrp9"] = np.log(f.atm_9 / f.har)
        q = config.DATA / f"bates_{s}.parquet"
        if q.exists():
            b = pd.read_parquet(q)
            f["b_vol"] = np.sqrt(b.v0)
            f["b_jump"] = np.sqrt(b.lam * (b.muJ ** 2 + b.sigJ ** 2))       # jump share of risk-neutral vol
            f["b_jratio"] = f.b_jump ** 2 / (f.b_jump ** 2 + b.v0)
            f["b_rho"], f["b_volvol"] = b.rho, b.xi
            f["b_rmse"] = b.rmse
        out.append(f.join(M.add_prefix("m_")).assign(sym=s))
    return pd.concat(out).rename_axis("date").set_index("sym", append=True)
