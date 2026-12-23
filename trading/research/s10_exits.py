"""Hold length and delay sensitivity of the fear-rebound family. Train window only."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.data import market
from optedge.features.price import price_features
B = {k: market.bars(k) for k in ("open","high","low","close","adj","volume")}; V = market.cboe()
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS]); P = P[P.date <= config.TRAIN_END]
def masks(lag):
    out = []
    for s in config.ETFS:
        f = price_features(*[B[k][s] for k in ("open","high","low","close","adj","volume")]); v = V.vix.reindex(f.index).ffill(); vr = v/v.rolling(10).mean(); ts = (V.vix/V.vix3m).reindex(f.index)
        m = pd.DataFrame({"vix>1.2": vr > 1.2, "vix>1.1&rsi2<15": (vr > 1.1) & (f.rsi2 < 15), "ibs<.15&rsi2<20": (f.ibs < .15) & (f.rsi2 < 20), "backwardation": ts > 1,
            "vix fading": (vr < .92) & (v.shift(5)/v.shift(5).rolling(20).mean() > 1.15), "down&trend": (f.z5 < -1) & (f.ma200 > 0)}, index=f.index)
        out.append(m.shift(lag).fillna(False).astype(bool).assign(sym=s).rename_axis("date").reset_index())
    return pd.concat(out)
plan = {"vix>1.2": ("long_call_50","m1"), "vix>1.1&rsi2<15": ("long_call_50","m1"), "ibs<.15&rsi2<20": ("long_call_50","w2"), "backwardation": ("long_call_50","w2"), "vix fading": ("put_credit_30_15","w1"), "down&trend": ("long_call_50","w2")}
rows = []
for lag in (0, 1):
    Q = P.merge(masks(lag), on=["date","sym"])
    for sg, (st, bk) in plan.items():
        g = Q[Q[sg] & (Q.struct == st) & (Q.bucket == bk)]
        row = {"signal": sg, "trade": f"{st}/{bk}", "delay_days": lag, "n": len(g)}
        for h in (1, 2, 3, 4, 5, 7):
            r = (g[f"pnl{h}"]/g.maxloss).dropna(); k = summarize(r, g.loc[r.index, "date"]); row[f"h{h}"] = f"{100*k['mean']:.1f} ({k['t']:.1f})"
        rows.append(row)
print("mean % return on risk (t-stat) by holding days"); print(pd.DataFrame(rows).to_string(index=False))
