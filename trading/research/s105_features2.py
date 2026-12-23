"""Richer feature set: bonds, credit, currencies, commodities, world and sector leadership, Fed calendar, overnight/intraday behaviour. Then: does it improve the walk-forward gate?"""
import sys, time, warnings, numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore"); from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "research"); import lab
from s97_sleeves import streams, sr
from optedge.backtest.fast import barriers


def extra(sym, ohlc, cb, until):
    """Cross-market features on the ETF's calendar. Yields and credit come with a one-day lag, everything else is known by 4 pm New York time."""
    X = pd.read_parquet("data/xasset.parquet")[:until]; c = ohlc[lab.INDEX[sym]].close; D = c.index; spx = np.log(ohlc["SPX"].close); r = spx.diff(); F = pd.DataFrame(index=D); al = lambda s, lag=0: s.dropna().shift(lag).reindex(D, method="ffill", limit=5)
    def mom(name, s, ks): 
        l = np.log(al(s)); sd = l.diff().rolling(63, min_periods=40).std()
        for k in ks: F[f"{name}_{k}"] = l.diff(k) / (sd * np.sqrt(k))
    tn = al(X["^TNX"]); sd = tn.diff().rolling(63).std(); F["tnx_5"], F["tnx_21"] = tn.diff(5) / (sd * 5 ** .5), tn.diff(21) / (sd * 21 ** .5); F["tnx_3y"] = tn.rolling(756, min_periods=250).rank(pct=True); F["slope"] = al(X["F_T10Y3M"], 1); F["bill_63"] = al(X["F_DGS3MO"], 1).diff(63); ba = al(X["F_BAA10Y"], 1); F["credit"] = ba.rolling(756, min_periods=250).rank(pct=True); F["credit_5"], F["credit_21"] = ba.diff(5), ba.diff(21)
    mom("dxy", X["DX-Y.NYB"], (5, 21)); mom("gold", X["GC=F"].fillna(X["^XAU"] if False else np.nan), (5, 21)); mom("oil", X["CL=F"], (5, 21)); mom("jpy", X["JPY=X"], (5, 21))
    for n, s in (("rut", ohlc["RUT"].close), ("ndx", ohlc["NDX"].close), ("bank", X["^BKX"]), ("sox", X["^SOX"]), ("util", X["XLU"]), ("staples", X["XLP"]), ("energy", X["XLE"]), ("em", X["EEM"])): mom(n + "_rel", al(s) / np.exp(spx.reindex(D)), (5, 21, 63) if n in ("rut", "ndx") else (21,))
    w = pd.concat([np.log(al(X[k])).diff() for k in ("^GDAXI", "^FTSE", "^N225", "^HSI")], axis=1).mean(axis=1); F["world_1"], F["world_5"] = w / w.rolling(63).std(), w.rolling(5).sum() / (w.rolling(63).std() * 5 ** .5); F["sb_corr"] = np.log(c).diff().rolling(63).corr(tn.diff()); F["vvix"] = np.log(al(X["^VVIX"])); F["vix9d"] = np.log(al(X["^VIX9D"]) / cb.vix.reindex(D)); F["epu"] = al(X["F_USEPUINDXD"].rolling(5).mean(), 1).rolling(252, min_periods=100).rank(pct=True)
    f = pd.read_csv("optedge/data/fomc.csv", parse_dates=["date"]).date.to_numpy().astype("datetime64[D]"); d = D.to_numpy().astype("datetime64[D]"); i = np.searchsorted(f, d, "right"); nx = f[np.minimum(i, len(f) - 1)]; pv = f[np.maximum(i - 1, 0)]; bd = lambda a, b: np.busday_count(a, b); F["fed_in"] = np.where(d >= np.datetime64("1994-01-01"), np.minimum(bd(d, nx), 11), 11); F["fed_ago"] = np.where(d >= np.datetime64("1994-02-05"), np.minimum(bd(pv, d), 11), 11)
    e = pd.read_parquet("data/etf_ohlc.parquet"); e = e[e.sym == sym].set_index("date"); on = np.log(e.open / e.close.shift()); it = np.log(e.close / e.open); s2 = np.log(e.close).diff().rolling(63).std()
    for k in (5, 21): F[f"night_{k}"], F[f"day_{k}"] = (on.rolling(k).sum() / (s2 * k ** .5)).reindex(D), (it.rolling(k).sum() / (s2 * k ** .5)).reindex(D)
    o = ohlc[lab.INDEX[sym]]; lr = np.log(c).diff(); F["skew63"] = lr.rolling(63).skew(); F["ac21"] = lr.rolling(42).corr(lr.shift()); F["ibs3"] = ((c - o.low) / (o.high - o.low).replace(0, np.nan)).rolling(3).mean(); F["up63"] = (lr > 0).rolling(63).mean(); F["voldn"] = np.log(lr.clip(upper=0).pow(2).rolling(21).mean() / lr.pow(2).rolling(21).mean()); wk = (D.day - 1) // 7; F["opex"] = ((D.weekday <= 4) & (pd.Series(D.day, D).between(15, 21))).astype(float); return F


TARGETS = {"fwd3": 3, "fwd5": 5, "fwd8": 8}


def build(until="2022-12-31"):
    T, cb, vix, ohlc = lab.tapes(until=until); out = []
    for s in T:
        base = lab.features(s, ohlc, cb); f = base.join(extra(s, ohlc, cb, until)).reindex(T[s].dates); c = np.log(ohlc[lab.INDEX[s]].close); sd = c.diff().rolling(63).std()
        for k, h in TARGETS.items(): f[k] = ((c.shift(-h) - c) / (sd * h ** .5)).reindex(f.index)
        f["sym"] = s; out.append(f)
    return pd.concat(out).rename_axis("date").reset_index().sort_values(["date", "sym"]).reset_index(drop=True), T, cb, ohlc


def fit_predict(X, y, tr, te, seed=0):
    """Three different learners on the same past; returns their predictions for the coming year."""
    z = np.clip(y[tr], -3, 3); med = X.iloc[tr].median(); A, B = X.iloc[tr], X.iloc[te]; Af, Bf = A.fillna(med).fillna(0), B.fillna(med).fillna(0)
    g = lgb.LGBMRegressor(n_estimators=200, learning_rate=.02, num_leaves=8, min_child_samples=300, subsample=.6, subsample_freq=1, colsample_bytree=.3, reg_lambda=50, verbose=-1, n_jobs=1, random_state=seed).fit(A, z).predict(B)
    r = make_pipeline(StandardScaler(), RidgeCV(np.logspace(2.5, 6, 8))).fit(Af.clip(-1e3, 1e3), z).predict(Bf.clip(-1e3, 1e3))
    e = ExtraTreesRegressor(200, max_depth=6, min_samples_leaf=150, max_features=.3, n_jobs=1, random_state=seed).fit(Af, z).predict(Bf); return g, r, e


def walk(D, cols, years=range(1996, 2023), targets=TARGETS, learners=("gbm", "ridge", "trees")):
    X = D[cols].astype(float); yr = D.date.dt.year.to_numpy()
    def job(t, y): v = D[t].to_numpy(float); tr = np.flatnonzero((D.date < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=15)).to_numpy() & np.isfinite(v)); te = np.flatnonzero(yr == y); return t, te, fit_predict(X, v, tr, te)
    P = pd.DataFrame(np.nan, D.index, [f"{t}|{l}" for t in targets for l in learners])
    for t, te, o in Parallel(18)(delayed(job)(t, y) for t in targets for y in years):
        for l, v in zip(learners, o): P.loc[te, f"{t}|{l}"] = v
    return P


def score(D, P):
    """Average percentile of the predictions among those made in the previous three years (SPY and QQQ together)."""
    P = P.copy(); P["date"] = D.date; R = pd.concat([P[c].rolling(1500, min_periods=300).rank(pct=True) for c in P if c != "date"], axis=1).mean(axis=1); return R.rolling(1500, min_periods=300).rank(pct=True)


ERA = [(1998, 2003), (2004, 2010), (2011, 2016), (2017, 2022)]
def report(name, D, sc, T, qs=(.33, .5, .67, .8), quiet=False):
    dates = T["SPY"].dates; yr = dates.year.to_numpy(); m = yr >= 1998; rows = []
    for q in qs:
        idx = call = callx = pcs = 0
        for s in T:
            w = pd.Series(sc.to_numpy(), D.date).where((D.sym == s).to_numpy()).dropna().reindex(dates).fillna(-1).to_numpy(); ok = w >= q; c = np.log(T[s].P[:, 3]); r = np.diff(c, prepend=c[0]); idx = idx + np.where(np.roll(ok, 1), r, 0) / 2
            V, E, ML, MG, K = T[s].paths([(1, 1, .30, 1)], 14); R, X = barriers(V, -E, np.array([.25, .25]), np.array([99., 99.]), np.array([5, 5]), np.array([1, 1]), .02, np.array([1, 0])); x = streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, ok, 5); call = call + x[:, 0] / 10; callx = callx + x[:, 1] / 10
        f = lambda x: f"{sr(x[m, None])[0]:.2f} (" + " ".join(f"{sr(x[(yr >= a) & (yr <= b), None])[0]:.2f}" for a, b in ERA) + ")"; rows.append({"model": name, "min score": q, "index next day": f(idx), "calls, close-only": f(call), "calls, intraday": f(callx), "h1": sr(call[(yr >= 1998) & (yr <= 2010), None])[0]})
    t = pd.DataFrame(rows)
    if not quiet: print(t.drop(columns="h1").to_string(index=False))
    return t


if __name__ == "__main__":
    t0 = time.time(); D, T, cb, ohlc = build(); D["is_qqq"] = (D.sym == "QQQ") * 1.
    for s in ("panic", "dip", "up", "stale", "down"): D["st_" + s] = (D.state == s) * 1.
    skip = {"date", "sym", "state", *TARGETS}; base = [c for c in lab.features("SPY", ohlc, cb).columns if c != "state"] + ["is_qqq"] + ["st_" + s for s in ("panic", "dip", "up", "stale", "down")]; allc = [c for c in D.columns if c not in skip]; new = [c for c in allc if c not in base]; print(len(base), "price features,", len(new), "new ones", f"{time.time() - t0:.0f}s"); D.to_parquet("data/features2.parquet"); pd.set_option("display.width", 250)
    Pb = walk(D, base); print(f"{time.time() - t0:.0f}s"); report("price features", D, score(D, Pb), T); Pa = walk(D, allc); print(f"{time.time() - t0:.0f}s"); report("all features", D, score(D, Pa), T); report("both averaged", D, score(D, pd.concat([Pb.add_prefix("b"), Pa.add_prefix("a")], axis=1)), T)
    pd.concat([D[["date", "sym", "state"]], Pb.add_prefix("base|"), Pa.add_prefix("all|")], axis=1).to_parquet("data/wf2.parquet"); print(f"{time.time() - t0:.0f}s")
