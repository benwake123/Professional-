"""Can a constrained nonlinear model time the index better than fixed rules? Leave-one-year-out, 1990-2022, SPX+NDX pooled."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from optedge import config
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; cb = pd.read_parquet("data/cboe.parquet"); cb = cb[cb.index <= config.VALID_END]
def feats(s):
    d = X[X.sym == s].set_index("date").sort_index(); d = d[d.index >= "1988-06-01"]; c, h, lo = d.close, d.high, d.low; l = np.log(c); r = l.diff(); sd = r.rolling(63).std(); v = cb.vix.reindex(c.index).ffill(limit=3)
    up = r.clip(lower=0).ewm(alpha=.5).mean(); dn = (-r.clip(upper=0)).ewm(alpha=.5).mean(); rv = np.sqrt((r ** 2).ewm(span=21).mean() * 252)
    f = pd.DataFrame({"trend": (l - np.log(c.rolling(200).mean())) / (sd * np.sqrt(200)), "z5": l.diff(5) / (sd * np.sqrt(5)), "z2": l.diff(2) / (sd * np.sqrt(2)), "z21": l.diff(21) / (sd * np.sqrt(21)), "rsi2": up / (up + dn), "ibs": ((c - lo) / (h - lo).replace(0, np.nan)).fillna(.5).rolling(2).mean(),
                      "vix63": np.log(v / v.rolling(63).mean()), "vix10": np.log(v / v.rolling(10).mean()), "vrp": np.log(v / 100 / rv), "vix": np.log(v), "dd": l - l.rolling(252, min_periods=60).max()})
    lx = np.log(X[X.sym == "SPX"].set_index("date").close).diff(); k = (r.rolling(63).std() / lx.reindex(r.index).rolling(63).std()).clip(.8, 2.2) if s == "NDX" else 1.
    iv = v / 100 * k * np.sqrt(5 / 252); f["y"] = ((c.shift(-5) / c - 1) / iv).clip(-4, 4); f["sym"] = s; f["fw"] = c.shift(-5) / c - 1
    return f[f.index >= "1990-06-01"].dropna()
D = pd.concat([feats("SPX"), feats("NDX")]).reset_index().sort_values(["date", "sym"]).reset_index(drop=True); F = ["trend", "z5", "z2", "z21", "rsi2", "ibs", "vix63", "vix10", "vrp", "vix", "dd"]
MONO = [0, -1, -1, 0, -1, -1, 1, 1, 1, 0, 0]
def cells(d):                                                      # fixed rules: the two validated states plus everything else
    T, dip, pan = d.trend > 0, d.z5 < -1, d.vix63 > .2; return np.select([pan & dip, pan, T & dip, ~T & dip, T], [0, 1, 2, 3, 4], 5)
def fit(Y, kind):
    te = D.date.dt.year == Y; a, b = D.date[te].min() - pd.Timedelta(days=14), D.date[te].max() + pd.Timedelta(days=14); tr = ~te & ~D.date.between(a, b); A, B = D[tr], D[te]
    if kind == "cells":
        m0 = A.y.mean(); g = A.y.groupby(cells(A)).agg(["mean", "size"]); n = g["size"] / 10.; k = 40.; w = (n * g["mean"] + k * m0) / (n + k); p = pd.Series(cells(B)).map(w).fillna(m0).to_numpy()
    elif kind == "gbm":
        p = np.mean([lgb.LGBMRegressor(n_estimators=120, learning_rate=.03, num_leaves=6, max_depth=3, min_child_samples=400, subsample=.5, subsample_freq=1, colsample_bytree=.6, reg_lambda=50, monotone_constraints=MONO, random_state=s, n_jobs=1, verbose=-1).fit(A[F], A.y).predict(B[F]) for s in range(5)], axis=0)
    else: p = np.full(len(B), A.y.mean())
    return pd.DataFrame({"i": B.index, kind: p})
J = Parallel(n_jobs=14)(delayed(fit)(Y, k) for k in ("const", "cells", "gbm") for Y in range(1990, 2023))
for k in ("const", "cells", "gbm"): D[k] = pd.concat([j for j in J if k in j]).set_index("i")[k]
D["blend"] = .5 * (D.cells + D.gbm)
sr = lambda x: x.mean() / x.std() * np.sqrt(50.4)
print("Sharpe of implied-vol-scaled weekly bets sized by the forecast (before option costs), leave-one-year-out"); rows = []
for s in ("SPX", "NDX"):
    for k in ("const", "cells", "gbm", "blend"):
        g = D[D.sym == s].set_index("date"); w = (g[k] / .1).clip(0, 5); o = {"idx": s, "model": k, "IC": np.corrcoef(g[k].rank(), g.y.rank())[0, 1] if g[k].std() > 0 else 0, "R2 vs mean %": 100 * (1 - ((g.y - g[k]) ** 2).sum() / ((g.y - g.const) ** 2).sum())}
        for a, b in (("1990", "2007"), ("2008", "2018"), ("2019", "2022"), ("1990", "2022")): o[f"{a[2:]}-{b[2:]}"] = sr((w * g.y)[a:b])
        rows.append(o)
print(pd.DataFrame(rows).round(3).to_string(index=False)); D.to_parquet("data/index_ml_dev.parquet")
print("\ncell means (y in implied-vol units):"); print(D.groupby(cells(D)).y.agg(["mean", "size"]).set_axis(["panic+dip", "panic", "up dip", "down dip", "up other", "down other"]).round(3).T.to_string())
