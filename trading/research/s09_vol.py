"""Forecast skill for next-5-day volatility, and whether the forecast gap to implied vol pays. Train only."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.data import market
from optedge.features.price import daily_var
from optedge.vol import har, garch
B = {k: market.bars(k) for k in ("open","high","low","close","adj")}
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS]); P = P[P.date <= config.TRAIN_END]
G = []
for s in config.ETFS:
    o,h,l,c,a = (B[k][s] for k in ("open","high","low","close","adj")); r = np.log(a).diff(); dv = daily_var(o,h,l,c)
    sf = pd.read_parquet(f"data/surf_{s}.parquet"); iv = sf.atm_9.where(sf.atm_9 > .05).fillna(sf.atm_30).reindex(dv.index)
    vx = market.cboe().vix.reindex(dv.index).ffill() / 100
    F = pd.DataFrame({"har": har.walk_forward(dv, r), "har_vix": har.walk_forward(dv, r, vx), "iv9": iv, "rv21": np.sqrt(dv.rolling(21).mean()*252)})
    g = pd.Series(np.nan, index=r.index); m = None
    for t in range(1000, len(r)):
        if (t - 1000) % 126 == 0: m = garch.fit(r.iloc[max(1, t-2000):t+1]); hh = None
        hseq = m.filter(r.iloc[max(1, t-250):t+1]) if hh is None or True else None
        g.iloc[t] = np.sqrt(m.forecast_total(hseq[-1], 5) / 5 * 252)
        if r.index[t] > pd.Timestamp(config.TRAIN_END): break
    F["garch"] = g
    F["real"] = np.sqrt(dv.rolling(5).mean().shift(-5) * 252); F["sym"] = s; G.append(F.rename_axis("date").reset_index())
G = pd.concat(G); G.to_parquet("data/volfc.parquet")
E = G[(G.date >= "2008-06-01") & (G.date <= config.TRAIN_END)].dropna()
qlike = lambda f, y: float(np.mean(y**2/f**2 - np.log(y**2/f**2) - 1))
print("QLIKE loss (lower better):", {k: round(qlike(E[k], E.real), 3) for k in ("har","har_vix","garch","iv9","rv21")}, "| corr:", {k: round(np.corrcoef(np.log(E[k]), np.log(E.real))[0,1], 3) for k in ("har","har_vix","garch","iv9","rv21")})
print("avg implied - realised, vol pts:", E.groupby("sym").apply(lambda x: round(100*(x.iv9 - x.real).mean(), 2), include_groups=False).to_dict())
G["gap"] = np.log(G.iv9 / G.har_vix)
P = P.merge(G[["date","sym","gap"]], on=["date","sym"])
P["q"] = P.groupby("sym").gap.transform(lambda x: pd.qcut(x, 5, labels=False))
rows = []
for (st, bk), g in P[P.struct.isin(["straddle","strangle_25","iron_condor_20_10","iron_condor_30_15","put_credit_30_15","long_call_50","long_put_50"]) & P.bucket.isin(["w1","m1"])].groupby(["struct","bucket"]):
    g = g.assign(ret=g.pnl5/g.maxloss).dropna(subset=["ret","q"])
    a = g.groupby("q").ret.mean()*100; k = summarize(g[g.q==4].ret, g[g.q==4].date); j = summarize(g[g.q==0].ret, g[g.q==0].date)
    rows.append((st, bk, *a.round(1), round(j["t"],1), round(k["t"],1)))
print("\nmean % return by quintile of implied/forecast vol (Q1 = options cheap, Q5 = rich)")
print(pd.DataFrame(rows, columns=["struct","bucket","Q1","Q2","Q3","Q4","Q5","t(Q1)","t(Q5)"]).to_string(index=False))
