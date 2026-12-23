"""Unconditional P&L of every structure, 5-day hold, full spread paid. Train window only."""
import numpy as np, pandas as pd
from optedge import config
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS])
P["ret"] = P.pnl5 / P.maxloss
P = P[(P.date <= config.TRAIN_END) & P.ret.notna()]
def agg(g):
    r = g.ret; m = g.groupby("date").ret.mean()          # one observation per day
    t = m.mean() / m.std() * np.sqrt(len(m) / 5)          # 5-day overlap -> 1/5 as many independent bets
    return pd.Series({"n": len(r), "mean%": 100*r.mean(), "t": t, "win%": 100*(r > 0).mean(), "p5%": 100*r.quantile(.05)})
T = P.groupby(["struct", "bucket"]).apply(agg, include_groups=False).unstack("bucket")
T = T[[("mean%", b) for b in ("w1","w2","m1")] + [("t", b) for b in ("w1","w2","m1")] + [("win%", b) for b in ("w1","m1")] + [("n","w1"),("n","m1")]]
print(T.round(1).to_string())
