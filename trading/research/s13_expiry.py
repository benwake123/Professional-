"""Hold-to-expiry weeklies (3-7 calendar days): only the entry spread is paid. Train window."""
import sys, numpy as np, pandas as pd
from optedge import config
from optedge.backtest import structures as st
from optedge.backtest.evaluate import summarize
from optedge.data import chains, market
st.BUCKETS["x"] = (5, 3, 7)
out = []
for s in config.ETFS:
    ch = chains.load(s); p = st.build_panel(ch, market.bars("close")[s], buckets=["x"]); out.append(p)
P = pd.concat(out)
# value at the first mark on/after expiry = settled P&L
P["dtx"] = P.dte
pn = P[[f"pnl{h}" for h in range(1, 8)]].to_numpy()
# number of trading days to expiry from the calendar of quote dates
cal = {s: pd.DatetimeIndex(sorted(P[P.sym == s].date.unique())) for s in config.ETFS}
allcal = market.bars("close").SPY.dropna().index
i0 = allcal.searchsorted(P.date); i1 = allcal.searchsorted(P.date + pd.to_timedelta(P.dte, "D"), side="right") - 1
P["h"] = i1 - i0
P["ret"] = np.where((P.h >= 1) & (P.h <= 7), pn[np.arange(len(P)), np.clip(P.h, 1, 7) - 1], np.nan) / P.maxloss
P.to_parquet("data/panel_x.parquet")
T = P[(P.date <= config.TRAIN_END) & P.ret.notna() & (P.h >= 2)]
rows = []
for nm, g in T.groupby("struct"):
    k = summarize(g.ret, g.date); by = g.groupby("sym").ret.mean()*100
    rows.append((nm, k["n"], 100*k["mean"], k["t"], 100*k["win"], k["pf"], *by.reindex(config.ETFS), 100*g[g.dte == 7].ret.mean(), 100*g[g.dte <= 4].ret.mean()))
print(pd.DataFrame(rows, columns=["struct","n","mean%","t","win%","PF","SPY","QQQ","IWM","7dte","3-4dte"]).round(1).sort_values("t", ascending=False).to_string(index=False))
