"""Maximum-Sharpe portfolio of option structures (long-only in defined-risk trades), leave-one-year-out, today's costs, 5-session holds. <= 2022."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
from optedge import config
from optedge.backtest.evaluate import load_panel
P = load_panel(tag="_modern", until=config.VALID_END); P["r"] = (P.pnl5 / P.maxloss).clip(-1.5, 8); P["id"] = P.sym + " " + P.struct + " " + P.bucket
M = P.pivot_table(index="date", columns="id", values="r"); M = M[M.index >= "2011-04-01"]; keep = M.notna().mean() > .8; M = M.loc[:, keep]; print("structures:", M.shape[1], "days:", len(M))
M = M.fillna(0.0); sr = lambda x: x.mean() / x.std() * np.sqrt(50.4)
def tang(R, lam):                                                   # Britten-Jones: regress 1 on returns; w >= 0; ridge towards zero
    sd = R.std(0) + 1e-9; Z = R / sd; n, k = Z.shape; w, _ = nnls(np.vstack([Z, np.sqrt(lam * n) * np.eye(k)]), np.r_[np.ones(n), np.zeros(k)]); w = w / sd; return w / max((np.abs(R @ w)).mean(), 1e-9)
def loyo(cols, lam):
    X = M[cols].to_numpy(); out = pd.Series(0., M.index); W = {}
    for Y in sorted(set(M.index.year)):
        te = M.index.year == Y; a, b = M.index[te][0] - pd.Timedelta(days=12), M.index[te][-1] + pd.Timedelta(days=12); tr = ~((M.index >= a) & (M.index <= b)); w = tang(X[tr], lam); out[te] = X[te] @ w; W[Y] = pd.Series(w * X[tr].std(0), cols)
    return out, pd.DataFrame(W)
groups = {"everything": list(M.columns), "SPY+QQQ only": [c for c in M if not c.startswith("IWM")], "bullish only": [c for c in M if any(k in c for k in ("long_call", "put_credit", "call_debit"))], "QQQ only": [c for c in M if c.startswith("QQQ")]}
rows = []
for g, cols in groups.items():
    for lam in (.003, .01, .03, .1, .3):
        o, W = loyo(cols, lam); ins = M[cols].to_numpy() @ tang(M[cols].to_numpy(), lam); rows.append({"set": g, "ridge": lam, "in-sample": sr(ins), "LEFT-OUT YEARS": sr(o), "11-14": sr(o[:"2014"]), "15-18": sr(o["2015":"2018"]), "19-22": sr(o["2019":]), "corr w/ QQQ": np.corrcoef(o, M["QQQ long_call_50 w2"])[0, 1], "worst": o.min() / o.std()})
        if g == "everything" and lam == .1: best = W
print(pd.DataFrame(rows).round(2).to_string(index=False)); print("\nbenchmark QQQ long_call_35 w2:", round(sr(M["QQQ long_call_35 w2"]), 2), " SPY put_credit_20_10 w2:", round(sr(M["SPY put_credit_20_10 w2"]), 2))
print("\nrisk weights of the 'everything' portfolio, average over folds:"); print((best / best.sum()).mean(axis=1).sort_values(ascending=False).head(14).round(3).to_string())
