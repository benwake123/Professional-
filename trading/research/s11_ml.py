"""Can the ensemble predict 5-day option returns out of sample? Predictions 2012-2018 (train window)."""
import time, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.features.build import etf_features
from optedge.ml.walkforward import walk_forward
t0 = time.time()
F = etf_features(); F.to_parquet("data/feat_etf.parquet"); print("features", F.shape, f"{time.time()-t0:.0f}s", flush=True)
F = F[F.index.get_level_values(0) >= "2008-01-01"]; F = F[F.index.get_level_values(0) <= config.TRAIN_END]
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS]); P = P[P.date <= config.TRAIN_END]
P["ret"] = P.pnl5/P.maxloss
d = F.index.get_level_values(0)
close = pd.read_parquet("data/bars.parquet").pivot(index="date", columns="sym", values="adj"); close = close[close.index <= config.TRAIN_END]
fw = (np.log(close).shift(-5) - np.log(close))[list(config.ETFS)].stack().reindex(F.index)
y_dir = fw / (F.har * (5/252)**.5)
def report(nm, pr, y):
    ok = pr.ens.notna() & y.notna(); dd = d[ok]
    print(f"\n[{nm}] OOS rank IC:", {c: round(pr[c][ok].rank().corr(y[ok].rank()), 3) for c in pr}, f"({time.time()-t0:.0f}s)")
    rows = []
    for st, bk in (("long_call_50","w2"),("long_call_50","m1"),("call_debit_60_30","m1"),("put_credit_30_15","w1"),("long_put_50","w2"),("put_debit_50_25","w2"),("straddle","m1")):
        r = P[(P.struct == st) & (P.bucket == bk)].set_index(["date","sym"]).ret
        q = pr.ens[ok].groupby(level=1).transform(lambda x: x.rank(pct=True))
        j = pd.DataFrame({"q": q, "r": r}).dropna(); j["b"] = pd.cut(j.q, [0,.1,.3,.7,.9,1], labels=["bot10","10-30","mid","70-90","top10"])
        top = j[j.b == "top10"]; bot = j[j.b == "bot10"]
        rows.append((f"{st}/{bk}", *(100*j.groupby("b", observed=True).r.mean()).round(1), round(summarize(top.r, top.index.get_level_values(0))["t"],1), round(summarize(bot.r, bot.index.get_level_values(0))["t"],1)))
    print(pd.DataFrame(rows, columns=["trade","bot10","10-30","mid","70-90","top10","t(top)","t(bot)"]).to_string(index=False), flush=True)
pr = walk_forward(F, y_dir, d, 2012, 2018); report("direction target", pr, y_dir); pr.to_parquet("data/ml_dir_train.parquet")
