"""ML trained on each structure's own net return. Out-of-sample 2012-2022, split at the validation line."""
import time, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.ml.walkforward import walk_forward
t0 = time.time()
F = pd.read_parquet("data/feat_etf.parquet"); F = F[F.index.get_level_values(0) >= "2008-01-01"]
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS])
rows = []
for st, bk in (("put_credit_30_15","w1"),("long_call_50","w2"),("straddle","m1"),("iron_condor_20_10","w1"),("long_put_50","w2")):
    g = P[(P.struct == st) & (P.bucket == bk)].set_index(["date","sym"]); y = (g.pnl5/g.maxloss)
    X = F.reindex(y.index); d = y.index.get_level_values(0)
    pr = walk_forward(X, y, d, 2012, 2022, models=("ridge","gbm"))
    for m in ("ridge","gbm","ens"):
        for lab, a, b in (("12-18","2012-01-01",config.TRAIN_END),("19-22","2019-01-01",config.VALID_END)):
            w = pr[m].notna() & y.notna() & (d >= a) & (d <= b)
            p, r, dd = pr[m][w], y[w], d[w]
            q = p.groupby(level=0).transform("size")*0 + p.rank(pct=True)
            top, bot = q > .8, q < .2; k = summarize(r[top], dd[top])
            rows.append((f"{st}/{bk}", m, lab, p.rank().corr(r.rank()), 100*r.mean(), 100*r[bot].mean(), 100*k["mean"], k["t"]))
R = pd.DataFrame(rows, columns=["trade","model","era","IC","all%","bot20%","top20%","t(top)"])
print(R.pivot_table(index=["trade","model"], columns="era", values=["IC","all%","bot20%","top20%","t(top)"]).round(2).to_string()); print(f"{time.time()-t0:.0f}s")
for r in R.itertuples(): config.log_trial(f"s18:{r.trade}|{r.model}|{r.era}|top20", mean=r._7/100, t=r._8)
