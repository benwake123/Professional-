"""Selling options only over the weekend: in at Thursday's or Friday's close, out at Monday's (or the first session after). Real quotes with today's spreads, SPY QQQ IWM, 2011-2022, percent of the money at risk."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from callgate import *; import optedge.backtest.structures as st
pd.set_option("display.width", 250); t0 = time.time(); L = lambda *a: [(x[0], x[1], x[2] / 100, 1) for x in a]
S_ = {"condor 20/10": L((-1, 1, 20), (1, 1, 10), (-1, -1, 20), (1, -1, 10)), "condor 30/15": L((-1, 1, 30), (1, 1, 15), (-1, -1, 30), (1, -1, 15)), "condor 16/5": L((-1, 1, 16), (1, 1, 5), (-1, -1, 16), (1, -1, 5)), "fly 50/20": L((-1, 1, 50), (1, 1, 20), (-1, -1, 50), (1, -1, 20)), "fly 50/10": L((-1, 1, 50), (1, 1, 10), (-1, -1, 50), (1, -1, 10)),
      "put spread 20/5": L((-1, -1, 20), (1, -1, 5)), "put spread 30/10": L((-1, -1, 30), (1, -1, 10)), "put spread 10/3": L((-1, -1, 10), (1, -1, 3)), "call spread 20/5": L((-1, 1, 20), (1, 1, 5)), "call spread 30/10": L((-1, 1, 30), (1, 1, 10))}
F = Path("data/r3_weekend.parquet"); P = real_shapes(S_, F, syms=("SPY", "QQQ", "IWM"), buckets=("w1", "w2")); print(len(P), f"{time.time() - t0:.0f}s"); bars = pd.read_parquet("data/bars.parquet"); D = bars[bars.sym == "SPY"].date.sort_values(); D = pd.DatetimeIndex(D[(D >= "2011-01-01") & (D <= "2022-12-31")]); nx = pd.Series(np.r_[(D[1:] - D[:-1]).days, 1], D)
g1 = nx.reindex(P.date).to_numpy(); g2 = nx.shift(-1).reindex(P.date).to_numpy(); wk = P.date.dt.dayofweek.to_numpy(); P["yr"] = P.date.dt.year; rows = []
for (k, b), q in P.groupby(["struct", "bucket"]):
    a1, a2, w = g1[q.index] if False else nx.reindex(q.date).to_numpy(), nx.shift(-1).reindex(q.date).to_numpy(), q.date.dt.dayofweek.to_numpy()
    for nm, m, h in (("last session > Monday", a1 >= 3, 1), ("one earlier > Monday", (a2 >= 3) & (a1 < 3), 2), ("other nights, 1", (a1 < 3) & (a2 < 3), 1), ("other nights, 2", (a1 < 3) & (a2 < 3), 2)):
        x = q[m]; r = (x[f"pnl{h}"] / x.maxloss); d = r.groupby(x.date).mean(); y = d.index.year; tv = d.mean() / d.std() * np.sqrt(len(d)); rows.append((k, b, nm, len(x), 100 * r.mean(), 100 * (r > 0).mean(), tv, d.mean() / d.std() * np.sqrt(len(d) / 12), 100 * d[y <= 2016].mean(), 100 * d[y > 2016].mean(), 100 * d.min(), 100 * (x.mid0.abs() - x.entry.abs()).abs().mean() / x.maxloss.mean() * 2))
A = pd.DataFrame(rows, columns=["structure", "expiry", "held", "n", "avg%", "win%", "t", "Sharpe/yr", "11-16", "17-22", "worst%", "cost% (round trip)"]); print(A.round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
