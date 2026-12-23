"""Real quotes only, 2011-2022: which call strike and expiry carries the edge, does IWM help, and which small put spread fits the days without a call signal?"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from callgate import *; import s109_gate_variants as g
pd.set_option("display.width", 250); FIVE = ("gbm", "gbm_small", "trees", "ridge", "logit"); L = lambda *a: [(x[0], x[1], x[2] / 100, 1) for x in a]
st.BUCKETS["w3"] = (21, 17, 26)
CALLS = {f"call_{d}": [(1, 1, d / 100, 1)] for d in (10, 15, 20, 25, 30, 40)}
PUTS = {f"ps_{a}_{b}": L((-1, -1, a), (1, -1, b)) for a, b in ((7, 2), (10, 3), (10, 5), (12, 4), (15, 5), (20, 5), (20, 10), (25, 10))}


def rows(P, S, name, bucket, sc, G, dates, credit, syms, q=None, below=None, cap=5):
    """Daily ladder on real quotes for one structure."""
    G = np.atleast_2d(np.array(G, float)); one = np.ones(len(G), int); tot = 0; rr, xx = [], []
    for s in syms:
        p = P[s, name, bucket]; C = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = np.nan_to_num(np.abs(p.entry.to_numpy(float)) if credit else ml); R, X = barriers(np.repeat(C[:, :, None], 4, 2).astype(np.float32), u, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), 0., one); ok = np.isfinite(ml) & np.isfinite(R[:, 0]) & (sc[s] >= 0)
        if q is not None: ok &= sc[s] >= q
        if below is not None: ok &= sc[s] < below
        tot = tot + streams(C, R.astype(float), X.astype(np.int64), np.where(np.isfinite(ml), ml, 1.), ok, cap) / (len(syms) * cap); rr.append(R[ok] / ml[ok, None]); xx.append(X[ok])
    return tot, np.vstack(rr), np.vstack(xx)


if __name__ == "__main__":
    t0 = time.time(); P = real_shapes(CALLS | PUTS, "data/real_grid.parquet", ("SPY", "QQQ", "IWM"), ("w1", "w2", "w3", "m1")); print(f"panel {len(P)} rows {time.time() - t0:.0f}s"); B = Book(("SPY", "QQQ", "IWM")); T, _, D = g.data(("SPY", "QQQ", "IWM")); W = g.walk(D, "call", FIVE, years=range(1994, 2023)); D["s"] = np.nan
    r = lambda s: s.rolling(1500, min_periods=450).rank(pct=True)
    for s in B.syms: k = D.sym == s; w = W[k]; D.loc[k, "s"] = (lambda z: z.rolling(750, min_periods=250).rank(pct=True))(pd.concat([w[c].rolling(750, min_periods=250).rank(pct=True) for c in w], axis=1).mean(axis=1))
    sc = scores(D, "s", B.dates); pd.to_pickle((sc, B.dates), "data/score3.pkl"); R = {k: q.drop_duplicates("date").set_index("date").reindex(B.dates) for k, q in P.groupby(["sym", "struct", "bucket"])}; yr = B.yr; new = (yr >= 2011) & (yr <= 2022); print(f"{time.time() - t0:.0f}s")
    G = [(.5, .6, 5, 1), (.25, INF, 5, 1), (.5, .6, 10, 1), (1., .6, 10, 1)]; out = []
    for d in CALLS:
        for b in ("w1", "w2", "w3", "m1"):
            for nm, sy in (("SPY+QQQ", ("SPY", "QQQ")), ("IWM", ("IWM",)), ("all three", B.syms)): x, a, h = rows(R, None, d, b, sc, G, B.dates, False, sy, q=.5); out += [(d, b, nm, str(G[i][:3]), sr(x[new])[i], 100 * np.nanmean(a[:, i] > 0), 100 * np.nanmean(a[:, i]), h[:, i].mean()) for i in range(len(G))]
    A = pd.DataFrame(out, columns=["call", "expiry", "ETFs", "exit", "SR", "win", "avg", "held"]); A["v"] = A.SR.map("{:.2f}".format) + " (" + A.avg.map("{:+.0f}".format) + "%, " + A.win.map("{:.0f}".format) + "%)"
    for nm in ("SPY+QQQ", "IWM", "all three"): print(f"\nREAL 2011-22 Sharpe (average per trade, win rate), {nm}"); print(A[A.ETFs == nm].pivot(index=["exit", "call"], columns="expiry", values="v")[["w1", "w2", "w3", "m1"]].to_string())
    out = []; G = [(.9, INF, 5, 1), (.9, INF, 10, 1), (.5, INF, 5, 1), (.9, 2., 10, 1)]
    for d in PUTS:
        for b in ("w1", "w2", "w3"):
            for nm, kw in (("filter <.5", dict(below=.5)), ("always", {})): x, a, h = rows(R, None, d, b, sc, G, B.dates, True, ("SPY", "QQQ"), **kw); out += [(d, b, nm, str(G[i][:3]), sr(x[new])[i], 100 * np.nanmean(a[:, i] > 0), 100 * np.nanmean(a[:, i]), h[:, i].mean(), 25200 * x[new, i].mean(), 100 * x[new, i].min()) for i in range(len(G))]
    A = pd.DataFrame(out, columns=["spread", "expiry", "when", "exit", "SR", "win", "avg", "held", "mean", "worst"]); A["v"] = A.SR.map("{:.2f}".format) + " (" + A.avg.map("{:+.1f}".format) + "%, " + A.win.map("{:.0f}".format) + "%)"; print("\nREAL put spreads, SPY+QQQ: Sharpe (average % of risk, win rate)"); print(A.pivot(index=["when", "exit", "spread"], columns="expiry", values="v").to_string()); print(f"{time.time() - t0:.0f}s")
