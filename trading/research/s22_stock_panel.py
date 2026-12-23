import time, numpy as np, pandas as pd
from optedge.data import stock_chains as sc
from optedge.backtest import stock_panel as sp
t0 = time.time(); c = sc.load("stocks"); print("rows", c["d"].size, f"{time.time()-t0:.0f}s", flush=True)
m, t = sp.build(c); print("meta", m.shape, "trades", t.shape, f"{time.time()-t0:.0f}s", flush=True)
m.to_parquet("data/stk_meta.parquet"); t.to_parquet("data/stk_trades.parquet")
j = t.merge(m[["date","sid","b","rs"]], on=["date","sid","b"]); j["dow"] = j.date.dt.dayofweek
s = j[j.st == "straddle"]
print("coverage of straddle exits by entry weekday, bucket, hold (share with a price):"); print(s.groupby(["dow","b"])[[f"g{h}" for h in sp.HOLDS]].agg(lambda x: x.notna().mean()).round(2).to_string())
print("synthetic leg share:", {h: round(s[f"syn{h}"].mean(), 3) for h in sp.HOLDS}); print("ATM rel spread pctiles by bucket:"); print(s.groupby("b").rs.quantile([.05,.1,.2,.3,.5]).unstack().round(3).to_string())
print("names per snapshot with rs<5%/8%/12%:", [round(s[(s.b == 1) & (s.rs < x)].groupby("date").size().mean()) for x in (.05,.08,.12)])
