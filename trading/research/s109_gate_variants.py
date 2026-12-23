"""Can the gate be made better, and does a bearish side exist? Each variant is a full walk-forward from 1996; judged on 1998-2010, confirmed on 2011-2022.
Trade: 30-delta option with 5-11 days left, sold at +25%, at most 5 sessions. Two exits: only at the close, or resting inside the day."""
import sys, time, warnings, itertools, numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore"); from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "research"); import lab
from s97_sleeves import streams, sr
from optedge.backtest.fast import barriers
INF = 99.; ERA = [(1998, 2003), (2004, 2010), (2011, 2016), (2017, 2022)]; BASE = None
TRADES = {"call": (1, .30, 7), "call14": (1, .30, 14), "put": (-1, .30, 7), "put14": (-1, .30, 14)}


def data(syms=("SPY", "QQQ"), until="2022-12-31"):
    T, cb, vix, ohlc = lab.tapes(until, syms=syms); out = []; P = {}
    for s in T:
        f = lab.features(s, ohlc, cb).reindex(T[s].dates)
        for nm, (cp, d, dte) in TRADES.items():
            V, E, ML, MG, K = T[s].paths([(1, cp, d, 1)], dte); R, X = barriers(V, -E, np.array([.25, .25]), np.array([INF, INF]), np.array([5, 5]), np.array([1, 1]), .02, np.array([1, 0])); P[s, nm] = (V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML); f[nm] = R[:, 0] / ML; f[nm + "_i"] = R[:, 1] / ML
        f["sym"] = s; out.append(f)
    D = pd.concat(out).rename_axis("date").reset_index().sort_values(["date", "sym"]).reset_index(drop=True); D["is_qqq"] = (D.sym == "QQQ") * 1.; D["is_iwm"] = (D.sym == "IWM") * 1.
    for s in ("panic", "dip", "up", "stale", "down"): D["st_" + s] = (D.state == s) * 1.
    D["term"] = D.term.fillna(-.1); D["skew"] = D["skew"].fillna(120); return T, P, D


COLS = lambda D: [c for c in D.columns if c not in ("date", "state", "sym", *TRADES, *[t + "_i" for t in TRADES])]
def learners(A, z, B, kind, seed):
    if kind == "gbm": return lgb.LGBMRegressor(n_estimators=150, learning_rate=.02, num_leaves=8, min_child_samples=300, subsample=.6, subsample_freq=1, colsample_bytree=.4, reg_lambda=50, verbose=-1, n_jobs=1, random_state=seed).fit(A, z).predict(B)
    if kind == "gbm_small": return lgb.LGBMRegressor(n_estimators=80, learning_rate=.03, num_leaves=4, min_child_samples=600, subsample=.5, subsample_freq=1, colsample_bytree=.3, reg_lambda=100, verbose=-1, n_jobs=1, random_state=seed).fit(A, z).predict(B)
    if kind == "trees": return ExtraTreesRegressor(150, max_depth=6, min_samples_leaf=150, max_features=.3, n_jobs=1, random_state=seed).fit(A, z).predict(B)
    if kind == "ridge": return make_pipeline(StandardScaler(), RidgeCV(np.logspace(2, 6, 9))).fit(A, z).predict(B)
    if kind == "logit": return make_pipeline(StandardScaler(), LogisticRegression(C=.003, max_iter=300)).fit(A, z > np.median(z)).predict_proba(B)[:, 1]


def walk(D, target, kinds, cols=None, seed=0, years=range(1996, 2023), window=None, every=1):
    X = D[cols or COLS(D)].astype(float); yr = D.date.dt.year.to_numpy(); v = D[target].to_numpy(float); fin = np.isfinite(v)
    def job(y, k):
        cut = (D.date < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=16)).to_numpy(); tr = np.flatnonzero(cut & fin & ((D.date >= pd.Timestamp(y - window, 1, 1)).to_numpy() if window else True)); te = np.flatnonzero(yr == y); z = np.clip(v[tr], *np.nanpercentile(v[tr], [1, 99])); med = X.iloc[tr].median(); return te, k, learners(X.iloc[tr].fillna(med).fillna(0), z, X.iloc[te].fillna(med).fillna(0), k, seed)
    P = pd.DataFrame(np.nan, D.index, list(kinds))
    for te, k, p in Parallel(18)(delayed(job)(y, k) for y in years for k in kinds): P.loc[te, k] = p
    return P


def percentile(P, n):
    r = lambda s: s.rolling(750 * n, min_periods=150 * n).rank(pct=True); return r(pd.concat([r(P[c]) for c in P], axis=1).mean(axis=1))


def evaluate(T, P, D, score, trade, q=.5, syms=None, cap=5, detail=False):
    dates = T["SPY"].dates; yr = dates.year.to_numpy(); tot = 0; syms = syms or list(T)
    for s in syms: w = pd.Series(score.to_numpy(), D.date)[(D.sym == s).to_numpy()].reindex(dates).fillna(-1).to_numpy(); tot = tot + streams(*P[s, trade], w >= q, cap) / (len(syms) * cap)
    m = yr >= 1998; e = [sr(tot[(yr >= a) & (yr <= b)]) for a, b in ERA]; h = sr(tot[(yr >= 1998) & (yr <= 2010)]), sr(tot[yr >= 2011])
    if detail: return tot
    return {f"{nm}": f"{sr(tot[m])[i]:.2f} | {h[0][i]:.2f} {h[1][i]:.2f} | " + " ".join(f"{x[i]:.2f}" for x in e) for i, nm in ((0, "close-only: all | 98-10 11-22 | by era"), (1, "intraday"))}


if __name__ == "__main__":
    t0 = time.time(); T, P, D = data(); rows = []; pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 80); S0 = {}
    for nm, tgt, kinds, kw in (("v1 mix", "call", ("gbm", "ridge", "logit"), {}), ("gbm", "call", ("gbm",), {}), ("gbm small", "call", ("gbm_small",), {}), ("trees", "call", ("trees",), {}), ("ridge", "call", ("ridge",), {}), ("logit", "call", ("logit",), {}), ("five models", "call", ("gbm", "gbm_small", "trees", "ridge", "logit"), {}), ("five, 14-day target", "call14", ("gbm", "gbm_small", "trees", "ridge", "logit"), {}), ("five, last 10 years only", "call", ("gbm", "gbm_small", "trees", "ridge", "logit"), dict(window=10))):
        S0[nm] = percentile(walk(D, tgt, kinds, **kw), 2)
        for q in (.5, .67): rows.append({"gate": nm, "score>=": q, **evaluate(T, P, D, S0[nm], "call", q)})
    print(pd.DataFrame(rows).to_string(index=False)); print(f"{time.time() - t0:.0f}s"); D.assign(score=S0["five models"], score14=S0["five, 14-day target"], v1=S0["v1 mix"]).to_parquet("data/gate_scores.parquet")
    print("\nBearish side: puts, gated by a model trained on puts"); rows = []; pp = percentile(walk(D, "put", ("gbm", "gbm_small", "trees", "ridge", "logit")), 2)
    for q in (0., .5, .8, .9): rows.append({"gate": "put model", "score>=": q, **evaluate(T, P, D, pp, "put", q)})
    for q in (.5, .8): rows.append({"gate": "low call score", "score>=": q, **evaluate(T, P, D, 1 - S0["five models"], "put", q)})
    print(pd.DataFrame(rows).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
