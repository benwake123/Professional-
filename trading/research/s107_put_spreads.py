"""The small put spread with a stop, in detail: strikes, width, expiry, target, stop. Then what happens when stops slip more, spreads widen and intraday values are judged harshly."""
import sys, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab, optedge.backtest.fast as fast
from s97_sleeves import streams, sr
from optedge.backtest.fast import barriers
INF = 99.; T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); m = yr >= 1991; ERA = [(1991, 2000), (2001, 2010), (2011, 2016), (2017, 2022)]; pd.set_option("display.width", 230)
G = np.array(list(itertools.product((.5, .75, .9, INF), (.5, .75, 1., 1.5, 2., 3., INF), (5, 10), (0, 1)))); F = {s: lab.features(s, ohlc, cb).reindex(dates).state.to_numpy() for s in T}


def run(a, b, dte, g=G, slip=.10, cross=1., ok=None, cap=5):
    tot = 0; R_, X_, M_ = [], [], []
    for s in T:
        V, E, ML, MG, K = T[s].paths([(-1, -1, a, 1), (1, -1, b, 1)], dte, cross=cross); R, X = barriers(V, E, g[:, 0], g[:, 1], g[:, 2].astype(int), np.ones(len(g), int), slip, g[:, 3].astype(int)); o = np.ones(len(dates), bool) if ok is None else ok[s]; tot = tot + streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, o & (E > 0), cap) / (2 * cap); R_.append((R / ML[:, None])[o & m]); X_.append(X[o & m]); M_.append((E / ML)[o & m])
    return tot, np.vstack(R_), np.vstack(X_), np.concatenate(M_)


if __name__ == "__main__":
    rows = []; t0 = time.time()
    for a, b in ((.05, .02), (.07, .03), (.10, .03), (.10, .05), (.10, .07), (.15, .05), (.15, .10), (.20, .10), (.20, .15), (.25, .20), (.30, .20), (.30, .25), (.40, .30)):
        for dte in (5, 7, 10, 14):
            x, R, X, cr = run(a, b, dte); S = sr(x[m]); e = [sr(x[(yr >= p) & (yr <= q)]) for p, q in ERA]
            for g in range(len(G)): rows.append((int(100 * a), int(100 * b), dte, *G[g], S[g], *(z[g] for z in e), 100 * x[m, g].mean() * 252, 100 * x[:, g].min(), 100 * np.nanmean(R[:, g] > 0), 100 * np.nanmean(R[:, g]), np.nanmean(X[:, g]), 100 * np.nanmean(cr)))
    A = pd.DataFrame(rows, columns=["short", "long", "dte", "tp", "sl", "tmax", "eod", "SR", "91-00", "01-10", "11-16", "17-22", "mean%/yr", "worst day%", "win%", "avg%", "held", "credit/risk%"]); A.to_parquet("data/put_spreads.parquet"); print(f"{len(A)} cells {time.time() - t0:.0f}s"); A["worst"] = A[["91-00", "01-10", "11-16", "17-22"]].min(axis=1)
    for z in (0, 1): print("\nintraday" if z == 0 else "\nclose-only"); print(A[A.eod == z].sort_values("SR", ascending=False).drop_duplicates(["short", "long", "dte"]).head(12).round(2).to_string(index=False))
    d = A[(A.eod == 0) & (A.tmax == 10) & (A.dte == 7) & (A.tp == .9)]; print("\nSharpe by strikes and stop (7 days, target 90% of the credit, intraday)"); print(d.pivot(index=["short", "long"], columns="sl", values="SR").round(2).to_string()); print("mean % a year with all margin used"); print(d.pivot(index=["short", "long"], columns="sl", values="mean%/yr").round(0).to_string())
    print("\nStress: 10/3 and 10/5 delta, 7 days, target 90%, stops 1 and 2 credits (intraday)"); g = np.array([(.9, 1., 10, 0), (.9, 2., 10, 0), (.9, INF, 10, 0)])
    for nm, kw in (("base: stop slips 10% of the credit", {}), ("stop slips 25%", dict(slip=.25)), ("stop slips 50%", dict(slip=.5)), ("spreads 50% wider", dict(cross=1.5)), ("spreads 2x wider and slip 25%", dict(cross=2., slip=.25))):
        for a, b in ((.10, .03), (.10, .05)): x, R, X, _ = run(a, b, 7, g, **kw); print(f"   {nm:36} {int(100 * a)}/{int(100 * b)}: SR " + " ".join(f"{v:.2f}" for v in sr(x[m])) + "   mean%/yr " + " ".join(f"{v:.0f}" for v in 100 * x[m].mean(0) * 252) + "   win% " + " ".join(f"{v:.0f}" for v in 100 * np.nanmean(R > 0, axis=0)))
