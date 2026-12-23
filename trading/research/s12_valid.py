"""Rules frozen on 2008-2018, now scored on 2019-2022 (validation)."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
F = pd.read_parquet("data/feat_etf.parquet")
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS]).set_index(["date","sym"])
v = np.exp(F.m_vix)
f5 = v.groupby("sym").shift(5); 
M = pd.DataFrame({
 "S1 panic: vix/ma10>1.2": F.m_vix_ma10 > np.log(1.2), "S1b vix/ma10>1.1 & rsi2<15": (F.m_vix_ma10 > np.log(1.1)) & (F.rsi2 < 15),
 "S2 washout: ibs<.15&rsi2<20": (F.ibs < .15) & (F.rsi2 < 20), "S3 backwardation": F.m_vix_ts > 0,
 "S5 dip in uptrend": (F.z5 < -1) & (F.ma200 > 0)})
vx = v.xs("SPY", level=1); fade = (vx/vx.rolling(10).mean() < .92) & (vx.shift(5)/vx.shift(5).rolling(20).mean() > 1.15)
M["S4 vix fade"] = fade.reindex(F.index.get_level_values(0)).to_numpy()
plan = {"S1 panic: vix/ma10>1.2": ("long_call_50","m1"), "S1b vix/ma10>1.1 & rsi2<15": ("long_call_50","m1"), "S2 washout: ibs<.15&rsi2<20": ("long_call_50","w2"),
        "S3 backwardation": ("long_call_50","w2"), "S4 vix fade": ("put_credit_30_15","w1"), "S5 dip in uptrend": ("long_call_50","w2")}
rows = []
for nm, (st, bk) in plan.items():
    q = P[(P.struct == st) & (P.bucket == bk)].join(M[nm].rename("m")); q = q[q.m.fillna(False).astype(bool)]
    r = (q.pnl5/q.maxloss).dropna(); d = r.index.get_level_values(0)
    for lab, w in (("train 08-18", d <= config.TRAIN_END), ("VALID 19-22", d > config.TRAIN_END)):
        k = summarize(r[w], d[w]); by = r[w].groupby(level=1).mean()
        rows.append((nm, f"{st}/{bk}", lab, k["n"], k["per_yr"], 100*k["mean"], k["t"], 100*k["win"], k["pf"], *(100*by.reindex(config.ETFS))))
    y = r.groupby(d.year).mean()*100
    print(nm.ljust(30), "by year:", " ".join(f"{a%100:02d}:{b:+.0f}" for a, b in y.items()))
print(pd.DataFrame(rows, columns=["rule","trade","window","n","days/yr","mean%","t","win%","PF","SPY%","QQQ%","IWM%"]).round(1).to_string(index=False))
