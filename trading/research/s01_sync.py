"""Are option quotes simultaneous with the underlying close? Compare parity-implied spot to the close."""
import sys
import numpy as np, pandas as pd
from optedge.data import chains, market

sym = sys.argv[1]
n = chains.build(sym)
ch = chains.load(sym)
c = ch.c
close = market.bars("close")[sym]; rf = market.rates(ch.dates)
adj = market.bars("adj")[sym]
rows = []
for i, dt in enumerate(ch.dates):
    s = ch.day_slice(i)
    if dt not in close.index: continue
    S = close[dt]; dte = c["e"][s] - c["d"][s]
    m = (dte >= 5) & (dte <= 35) & (np.abs(c["k"][s] / S - 1) < .015) & (c["bid"][s] > 0)
    if m.sum() < 4: continue
    e, k, cp = c["e"][s][m], c["k"][s][m], c["cp"][s][m]
    mid = (c["bid"][s][m] + c["ask"][s][m]) / 2
    df = pd.DataFrame(dict(e=e, k=k, cp=cp, mid=mid, T=dte[m] / 365)).pivot_table(index=["e", "k", "T"], columns="cp", values="mid").dropna()
    if df.empty or df.shape[1] < 2: continue
    kk = df.index.get_level_values("k").values; T = df.index.get_level_values("T").values
    imp = df[1].values - df[-1].values + kk * np.exp(-rf[dt] * T)
    near = np.argsort(T)[:6]
    rows.append((dt, np.median(imp[near]) / S - 1))
g = pd.Series(dict(rows)) * 1e4
nxt = adj.pct_change().shift(-1).reindex(g.index) * 1e4
y = g.groupby(g.index.year)
print(sym, "rows", n, "| gap in bp of spot (implied - close)")
print(pd.DataFrame({"median": y.median(), "mad": y.apply(lambda x: (x - x.median()).abs().median()), "p99abs": y.apply(lambda x: x.abs().quantile(.99)), "n": y.size()}).round(1).T.to_string())
print("corr(gap, next-day return) =", round(g.clip(-60, 60).corr(nxt), 3))
