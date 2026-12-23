"""Cross-sectional features for single-stock options. Every value is known at the snapshot's close."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .price import daily_var


def bar_features(B: dict[str, pd.DataFrame], mkt: pd.Series) -> dict[str, pd.DataFrame]:
    """Wide (date x symbol) frames from daily bars. mkt = SPY log returns."""
    o, h, l, c, a, v = (B[k] for k in ("open", "high", "low", "close", "adj", "volume"))
    r = np.log(a).diff()
    F = {f"r{n}": r.rolling(n, min_periods=max(n - 2, 1)).sum() for n in (1, 3, 5, 10, 21, 63, 126, 252)}
    F["mom"] = F["r252"] - F["r21"]
    dv = pd.DataFrame({s: daily_var(o[s], h[s], l[s], c[s]) for s in c})
    for n in (5, 21, 63):
        F[f"rv{n}"] = np.sqrt(dv.rolling(n, min_periods=int(n * .8)).mean() * 252)
    F["rv252"] = np.sqrt(dv.rolling(252, min_periods=120).mean() * 252)
    m = mkt.reindex(r.index)
    cov = r.rolling(126, min_periods=80).cov(m)
    F["beta"] = cov.div(m.rolling(126, min_periods=80).var(), axis=0)
    res = r - F["beta"].shift(1).mul(m, axis=0)
    F["ivol"] = res.rolling(63, min_periods=40).std() * 252 ** .5
    F["res5"], F["res21"] = res.rolling(5).sum(), res.rolling(21).sum()
    F["s_pca"] = pca_residual_score(r)
    for n in (20, 50, 200):
        F[f"ma{n}"] = a / a.rolling(n, min_periods=int(n * .8)).mean() - 1
    F["hi52"] = a / a.rolling(252, min_periods=120).max() - 1
    F["lo52"] = a / a.rolling(252, min_periods=120).min() - 1
    F["max5"] = r.rolling(21).max()
    F["ibs"] = ((c - l) / (h - l).where(h > l)).clip(0, 1)
    dvol = np.log((c * v).where(v > 0))
    F["dvol"] = dvol.rolling(21, min_periods=15).mean()
    F["vshock"] = dvol.rolling(3).mean() - dvol.rolling(63, min_periods=40).mean()
    F["gap1"] = np.log(o / c.shift(1))
    return F


def pca_residual_score(r: pd.DataFrame, win=60, refit=5, k=15, top=700) -> pd.DataFrame:
    """Avellaneda-Lee (2010) style s-score: how stretched a stock is versus its statistical factors."""
    X = r.to_numpy()
    out = np.full(X.shape, np.nan)
    load = None
    for t in range(252, len(X)):
        if (t - 252) % refit == 0:
            W = X[t - 251:t + 1]
            ok = np.where(np.isfinite(W).all(0) & (W.std(0) > 1e-5))[0]
            if ok.size < 50:
                continue
            sd = W[:, ok].std(0)
            Z = (W[:, ok] - W[:, ok].mean(0)) / sd
            U, S, Vt = np.linalg.svd(Z[:, :], full_matrices=False)
            load = (ok, Vt[:k].T, sd)
        if load is None:
            continue
        ok, V, sd = load
        Z = np.nan_to_num(X[t - win + 1:t + 1][:, ok] / sd)
        e = Z - (Z @ V) @ V.T
        cum = e.cumsum(0)
        out[t, ok] = (cum[-1] - cum.mean(0)) / (cum.std(0) + 1e-9)
    return pd.DataFrame(out, index=r.index, columns=r.columns)


def earnings_features(sess: pd.DatetimeIndex, cal: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Days to next / since last report, and the typical size of past earnings moves.

    `react` is the first session whose close reflects the news: same day for pre-market reports,
    next session for after-close reports.
    """
    r = np.log(close).diff().abs()
    out = {k: pd.DataFrame(np.nan, index=sess, columns=close.columns) for k in ("dte_e", "dse_e", "emove", "emove_last", "n_e", "after")}
    pos = {d: i for i, d in enumerate(sess)}
    cal = cal[cal.act_symbol.isin(close.columns)].drop_duplicates(["act_symbol", "date"])
    for s, g in cal.groupby("act_symbol"):
        g = g.sort_values("date")
        i = sess.searchsorted(g.date.to_numpy())
        amc = (g.when == "After market close").to_numpy()
        react = np.where(amc, np.where(np.isin(g.date.to_numpy(), sess), i + 1, i), i)
        ok = (react > 0) & (react < len(sess))
        react, amc = react[ok], amc[ok]
        if not react.size:
            continue
        mv = r[s].to_numpy()[react]
        j = np.searchsorted(react, np.arange(len(sess)), side="right")     # reports already reacted to, as of each session
        nxt = np.where(j < react.size, react[np.clip(j, 0, react.size - 1)], -1)
        t = np.arange(len(sess))
        out["dte_e"][s] = np.where(nxt >= 0, nxt - t, np.nan)              # sessions until the reaction session (>= 1)
        out["dse_e"][s] = np.where(j > 0, t - react[np.clip(j - 1, 0, react.size - 1)], np.nan)
        cm = pd.Series(mv).expanding().mean().to_numpy()
        roll = pd.Series(mv).rolling(6, min_periods=1).mean().to_numpy()
        out["emove"][s] = np.where(j > 0, roll[np.clip(j - 1, 0, react.size - 1)], np.nan)
        out["emove_last"][s] = np.where(j > 0, mv[np.clip(j - 1, 0, react.size - 1)], np.nan)
        out["n_e"][s] = j
    return out


def _ns(d: pd.DataFrame, *cols) -> pd.DataFrame:
    """pandas refuses to join dates of different precision; everything here is nanoseconds."""
    return d.assign(**{c: d[c].astype("datetime64[ns]") for c in cols})


def surprise_features(sess, cal, eps) -> pd.DataFrame:
    """Latest standardised EPS surprise, available from the reaction session on. Long format (date, sym)."""
    eps, cal, sess = _ns(eps, "period_end_date"), _ns(cal, "date"), sess.astype("datetime64[ns]")
    e = eps.dropna(subset=["reported", "estimate"]).sort_values(["act_symbol", "period_end_date"]).copy()
    e["sur"] = (e.reported - e.estimate) / (e.estimate.abs().clip(lower=.05))
    e["sur4"] = e.groupby("act_symbol").sur.transform(lambda x: x.rolling(4, min_periods=1).mean())
    c = cal[["act_symbol", "date", "when"]].sort_values("date")
    m = pd.merge_asof(c, e[["act_symbol", "period_end_date", "sur", "sur4"]].sort_values("period_end_date"), left_on="date", right_on="period_end_date",
                      by="act_symbol", direction="backward", tolerance=pd.Timedelta(days=100)).dropna(subset=["sur"])
    i = sess.searchsorted(m.date.to_numpy()) + (m.when != "Before market open").to_numpy().astype(int)
    m = m[(i < len(sess))].assign(avail=sess[i[i < len(sess)]])
    return m[["act_symbol", "avail", "sur", "sur4"]].rename(columns={"act_symbol": "sym"}).sort_values("avail")


ZR = {"Strong Buy": 2, "Buy": 1, "Hold": 0, "Sell": -1, "Strong Sell": -2}
GR = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}


def analyst_features(z: pd.DataFrame) -> pd.DataFrame:
    """Weekly analyst-revision rank and its change; usable from the next day."""
    z = _ns(z, "date").sort_values("date")
    z["zr"] = z["rank"].map(ZR)
    z["zmom"], z["zval"], z["zgro"] = z.momentum.map(GR), z.value.map(GR), z.growth.map(GR)
    z["zr_chg"] = z.zr - z.groupby("act_symbol").zr.shift(4)
    z["avail"] = z.date + pd.Timedelta(days=1)
    return z.rename(columns={"act_symbol": "sym"})[["sym", "avail", "zr", "zr_chg", "zmom", "zval", "zgro"]].sort_values("avail")
