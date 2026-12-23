"""Signals x structures on real option prices. Train window (2008-2018) only."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.data import market
from optedge.features.price import price_features
B = {k: market.bars(k) for k in ("open","high","low","close","adj","volume")}
V = market.cboe(); vix = V.vix
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS])
P = P[P.date <= config.TRAIN_END]
S = []
for s in config.ETFS:
    f = price_features(*[B[k][s] for k in ("open","high","low","close","adj","volume")])
    v = vix.reindex(f.index).ffill(); vr = v / v.rolling(10).mean(); ts = (V.vix / V.vix3m).reindex(f.index)
    S.append(pd.DataFrame({"sym": s, "all": True, "vix>1.1": vr > 1.1, "vix>1.2": vr > 1.2, "vix>1.1&rsi2<15": (vr > 1.1) & (f.rsi2 < 15),
        "rsi2<10": f.rsi2 < 10, "rsi2<10&>ma200": (f.rsi2 < 10) & (f.ma200 > 0), "ibs<.15&rsi2<20": (f.ibs < .15) & (f.rsi2 < 20), "bb<-2&>ma200": (f.bb20 < -2) & (f.ma200 > 0),
        "backwardation": ts > 1, "contango<.85": ts < .85, "vix fading": (vr < .92) & (v.shift(5) / v.shift(5).rolling(20).mean() > 1.15), "lowvol up": (v < 15) & (f.ma50 > 0),
        "down&trend": (f.z5 < -1) & (f.ma200 > 0) }, index=f.index).rename_axis("date").reset_index())
S = pd.concat(S); names = [c for c in S if c not in ("date", "sym")]
P = P.merge(S, on=["date", "sym"], how="left")
rows = []
for sg in names:
    q = P[P[sg].fillna(False).astype(bool)]
    for (st, bk), g in q.groupby(["struct", "bucket"]):
        r = (g.pnl5 / g.maxloss).dropna()
        if len(r) < 60: continue
        k = summarize(r, g.loc[r.index, "date"]); by = (g.pnl5 / g.maxloss).groupby(g.sym).mean()
        rows.append({"signal": sg, "struct": st, "bucket": bk, **k, "min_sym": by.min()})
R = pd.DataFrame(rows); R.to_parquet("data/s07.parquet")
print(len(R), "combinations; share with t>2:", round((R.t > 2).mean(), 3), "| best per signal:")
top = R.sort_values("t", ascending=False).groupby("signal").head(3).sort_values(["signal", "t"], ascending=[True, False])
print(top[["signal","struct","bucket","n","per_yr","mean","t","win","pf","p05","min_sym"]].round(3).to_string(index=False))
for r in R.itertuples(): config.log_trial(f"s07:{r.signal}|{r.struct}|{r.bucket}|h5", mean=r.mean, sd=r.sd, n=r.n, t=r.t)
