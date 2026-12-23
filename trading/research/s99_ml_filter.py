"""Machine learning as a gatekeeper: each year, models trained only on earlier years predict which trades will pay; do the ones they like do better, in every era?"""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "research"); from s98_signals import TR
warnings.filterwarnings("ignore"); D = pd.read_parquet("data/signal_table.parquet"); D = D.sort_values(["date", "sym"]).reset_index(drop=True)
num = [c for c in D.columns if c not in ("date", "state", "sym", "fwd5", *TR, *[t + "|h" for t in TR])]
D["is_qqq"] = (D.sym == "QQQ").astype(float)
for s in ("panic", "dip", "up", "stale", "down"): D["st_" + s] = (D.state == s).astype(float)
X = D[num + ["is_qqq"] + ["st_" + s for s in ("panic", "dip", "up", "stale", "down")]].astype(float); X["term"] = X.term.fillna(-.1); X["skew"] = X["skew"].fillna(120); yr = D.date.dt.year.to_numpy(); eras = {"97-03": (1997, 2003), "04-10": (2004, 2010), "11-16": (2011, 2016), "17-22": (2017, 2022)}


def one(t, y):
    """Predictions for year y from a boosted tree, a ridge and a logistic model trained on trades closed before it."""
    v = D[t].to_numpy(float); tr = np.flatnonzero((yr < y) & np.isfinite(v)); tr = tr[: -30]; te = np.flatnonzero((yr == y) & np.isfinite(v)); z = np.clip(v[tr], *np.nanpercentile(v[tr], [1, 99])); med = X.iloc[tr].median(); A, B = X.iloc[tr].fillna(med), X.iloc[te].fillna(med)
    g = lgb.LGBMRegressor(n_estimators=150, learning_rate=.02, num_leaves=8, min_child_samples=300, subsample=.6, subsample_freq=1, colsample_bytree=.4, reg_lambda=50, verbose=-1, n_jobs=1).fit(A, z).predict(B)
    r = make_pipeline(StandardScaler(), RidgeCV(np.logspace(2, 6, 9))).fit(A, z).predict(B); l = make_pipeline(StandardScaler(), LogisticRegression(C=.003, max_iter=300)).fit(A, z > np.median(z)).predict_proba(B)[:, 1]
    return pd.DataFrame({"i": te, "gbm": g, "ridge": r, "logit": l})


if __name__ == "__main__":
    t0 = time.time(); targets = ["call30 30d tp25", "call30 14d tp25", "pcs10 7d tp90 sl1", "pcs25 7d tp50", "fwd5"]
    out = Parallel(18)(delayed(one)(t, y) for t in targets for y in range(1997, 2023)); k = 0
    for t in targets:
        P = pd.concat(out[k:k + 26]).set_index("i"); k += 26; d = D.loc[P.index].assign(**P); 
        for m in ("gbm", "ridge", "logit"): d["rk_" + m] = d[m].groupby(d.date.dt.year).rank(pct=True)
        d["rk_mix"] = d[["rk_gbm", "rk_ridge", "rk_logit"]].mean(axis=1).groupby(d.date.dt.year).rank(pct=True); scale = 1 if t == "fwd5" else 100; print(f"\n{t}: average result % of the trades each model ranks in its bottom / middle / top third (within the year)")
        for g in ("all", "up"):
            e = d if g == "all" else d[d.state == "up"]
            for m in ("gbm", "ridge", "logit", "mix"):
                q = pd.cut(e["rk_" + m], [0, 1 / 3, 2 / 3, 1.01], labels=["low", "mid", "top"]); tab = {n: e[(e.date.dt.year >= a) & (e.date.dt.year <= b)].groupby(q, observed=True)[t].mean() * scale for n, (a, b) in eras.items()}; print(f"   {g:3} {m:5} " + "   ".join(f"{n}: {v.get('low', np.nan):+5.2f} {v.get('mid', np.nan):+5.2f} {v.get('top', np.nan):+5.2f}" for n, v in tab.items()))
    print(f"{time.time() - t0:.0f}s")
