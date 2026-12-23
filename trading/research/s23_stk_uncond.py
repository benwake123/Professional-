import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from stk_common import *
from optedge import config
from optedge.backtest.evaluate import summarize
m = meta_table(config.STOCK_TRAIN_END, .08)
sess = sessions()
B = pd.read_parquet("data/stk_bars.parquet", columns=["sym"]).sym.unique(); lq = m.groupby("sym").size().sort_values(ascending=False)
print("liquid names:", len(lq), "| missing from Yahoo:", round(1-lq.index.isin(B).mean(), 2), "| share of rows missing:", round(m[~m.sym.isin(B)].shape[0]/len(m), 3))
m = next_earnings(m, config.STOCK_TRAIN_END, sess)
t = trades(config.STOCK_TRAIN_END).merge(m[["date","sid","b","rs","iv","spot","de","s4","s5"]], on=["date","sid","b"])
t = t[(t.date >= "2020-02-01")]
rows = []
for H, dow in ((4, 0), (5, 2)):
    q = t[(t.date.dt.dayofweek == dow) & t[f"g{H}"].notna()]; q = q[(q[f"s{H}"]/q.spot).between(.6, 1.7)]
    for x in (0., .5, 1.): q[f"n{x}"] = sp.net_return(q, H, x)
    q["ev"] = np.where(q.de <= H, "EARN", "none"); q = q[q["n1.0"].notna()]
    for (st, b, ev), g in q.groupby(["st","b","ev"], observed=True):
        if len(g) < 100: continue
        rows.append((st, b, f"H{H}", ev, len(g), *(100*g[f"n{x}"].clip(-1, 10).mean() for x in (0.,.5,1.)), summarize(g["n0.5"].clip(-1,10), g.date)["t"]))
R = pd.DataFrame(rows, columns=["st","b","H","ev","n","mid","half","full","t_half"])
print("mean % on risk: at mid / half-spread / full spread"); print(R[R.b.isin([0,1])].pivot_table(index=["st","b"], columns=["ev","H"], values=["n","mid","half","full","t_half"], observed=True).swaplevel(0,1,axis=1).sort_index(axis=1).round(1)[["EARN","none"]].to_string())
