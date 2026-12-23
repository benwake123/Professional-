"""Around the winner: strike, expiry, target, stop, time limit, earliest exit. Looking for a plateau, not a peak. Gate = walk-forward score >= 0.5."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s97_sleeves import streams, sr
from optedge.backtest.fast import barriers
pd.set_option("display.width", 220); INF = 99.; T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); eras = [(1998, 2003), (2004, 2010), (2011, 2016), (2017, 2022)]; Q = pd.read_parquet("data/ml_scores.parquet"); Q = Q[Q.trade == "call30 14d tp25"]; SC = {s: Q[Q.sym == s].set_index("date").score.reindex(dates).fillna(-1).to_numpy() for s in T}; rows = []
G = np.array([(tp, sl, tm, hm) for tp in (.15, .2, .25, .3, .4, .5, .75, 1., 1.5, 2., INF) for sl in (.25, .35, .5, .7, INF) for tm in (3, 5, 7, 10) for hm in (1, 2, 3)])
for d in (15, 20, 25, 30, 35, 40, 50, 60, 70):
    for dte in (7, 10, 14, 21, 30, 45):
        tot = 0; rr, xx = [], []
        for s in T:
            V, E, ML, MG, K = T[s].paths([(1, 1, d / 100, 1)], dte); R, X = barriers(V, -E, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), .02, np.zeros(len(G), int)); ok = SC[s] >= .5; tot = tot + streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, ok, 5) / 10; m = ok & (yr >= 1998); rr.append(R[m] / ML[m, None]); xx.append(X[m])
        r, x = np.vstack(rr), np.vstack(xx); a = sr(tot[yr >= 1998]); e = [sr(tot[(yr >= p) & (yr <= q)]) for p, q in eras]
        for g in range(len(G)): rows.append((d, dte, *G[g], a[g], *(z[g] for z in e), 100 * np.nanmean(r[:, g] > 0), 100 * np.nanmean(r[:, g]), 100 * np.nanmean(r[r[:, g] <= 0, g]), x[:, g].mean(), 100 * tot[yr >= 1998, g].mean() * 252, 100 * tot[:, g].min()))
A = pd.DataFrame(rows, columns=["delta", "dte", "tp", "sl", "tmax", "hmin", "SR", "98-03", "04-10", "11-16", "17-22", "win%", "avg%", "avg loss%", "held", "mean%/yr", "worst day%"]); A.to_parquet("data/call_grid.parquet"); A["worst"] = A[["98-03", "04-10", "11-16", "17-22"]].min(axis=1)
b = A[(A.sl > 9) & (A.hmin == 1)]; print("Sharpe by strike and expiry (target 25%, 5 sessions, no stop)"); print(b[(b.tp == .25) & (b.tmax == 5)].pivot(index="delta", columns="dte", values="SR").round(2).to_string())
c = A[(A.delta == 30) & (A.dte == 14) & (A.hmin == 1)]; print("\n30-delta, 14 days. Sharpe by target and stop (5 sessions)"); print(c[c.tmax == 5].pivot(index="sl", columns="tp", values="SR").round(2).to_string()); print("win %"); print(c[c.tmax == 5].pivot(index="sl", columns="tp", values="win%").round(0).to_string()); print("average % of premium"); print(c[c.tmax == 5].pivot(index="sl", columns="tp", values="avg%").round(1).to_string()); print("Sharpe by target and time limit, no stop"); print(c[c.sl > 9].pivot(index="tmax", columns="tp", values="SR").round(2).to_string())
print("\nEarliest exit day (30-delta 14d, no stop, 5 sessions): Sharpe by target"); h = A[(A.delta == 30) & (A.dte == 14) & (A.sl > 9) & (A.tmax == 5)]; print(h.pivot(index="hmin", columns="tp", values="SR").round(2).to_string()); print("average sessions held"); print(h.pivot(index="hmin", columns="tp", values="held").round(1).to_string())
print("\nBest with earliest exit on day 3:"); print(A[A.hmin == 3].sort_values("SR", ascending=False).head(8).round(2).to_string(index=False)); print("\nBest where target > stop:"); print(A[(A.tp > A.sl) & (A.tp < 9)].sort_values("SR", ascending=False).head(8).round(2).to_string(index=False)); print("\nBest overall:"); print(A.sort_values("SR", ascending=False).head(12).round(2).to_string(index=False))
