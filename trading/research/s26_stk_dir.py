"""Directional ML: predict the stock's move over the hold in units of implied vol, then trade it with options."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s25_stk_ml import *
t0 = time.time()
t = table("straddle"); t = t.drop_duplicates(["date","sid"]).reset_index(drop=True)          # one row per name-day
y = (np.log(t.s1/t.spot)/(t.iv*np.sqrt(t.H/365))).clip(-4, 4); y = y - y.groupby(t.date).transform("mean")      # market-neutral target
X = t[[c for c in t.columns if c not in drop]].astype(float)
p = walk_forward(X, y, t.date, 2021, 2023, months=6, purge=10); t = t[["date","sid","H","s1","spot","iv","rs"]].join(p); t["y"] = y
t.to_parquet("data/stk_pred_dir.parquet"); t = t[t.ens.notna()]; t["era"] = np.where(t.date <= config.STOCK_TRAIN_END, "2021", "22-23")
t["r"] = 100*(t.s1/t.spot-1); t["rx"] = t.r - t.groupby("date").r.transform("mean"); t["dec"] = np.ceil(t.groupby("date").ens.rank(pct=True)*10).astype(int)
print("IC:", {f"{e}/{m}": round(g.groupby("date").apply(lambda d: d[m].rank().corr(d.y.rank()), include_groups=False).mean(), 3) for e, g in t.groupby("era") for m in ("ridge","gbm","mlp","ens")})
print("market-relative stock return by decile, %"); print(t.groupby(["era","dec"]).rx.mean().unstack(0).round(2).T.to_string())
O = T.merge(t[["date","sid","dec","era"]], on=["date","sid"]); rows = []
for st, d in (("call50",10),("cdebit",10),("pcredit",10),("put50",1),("pdebit",1),("ccredit",1)):
    for b in (0,1,2):
        for e in ("2021","22-23"):
            g = O[(O.st == st) & (O.b == b) & (O.dec == d) & (O.era == e) & (O.rs < .08)]; al = O[(O.st == st) & (O.b == b) & (O.era == e) & (O.rs < .08)]
            f = lambda q, x: ((q.g - x*(q.hs0+q.hs1) - .014*q.nleg)/(q.ml + x*q.hs0)).clip(-1.2, 8); k = summarize(f(g, .5), g.date)
            rows.append((st, b, d, e, len(g), 100*f(g,0).mean(), 100*k["mean"], k["t"], 100*f(g,1).mean(), 100*f(al,.5).mean()))
print(pd.DataFrame(rows, columns=["st","b","dec","era","n","mid","half","t","full","all names half"]).round(1).to_string(index=False)); print(f"{time.time()-t0:.0f}s")
