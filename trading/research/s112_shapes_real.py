"""The same filter, other shapes: put credit spreads (high win rate), call spreads, risk reversals. Model quotes 1998-2010 choose the exit, real quotes 2011-2022 check it. Exits at the close only."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from pathlib import Path
from callgate import real_shapes, Book, INF, scores, sr, streams, chains, st, modernize, spread_table, barriers
pd.set_option("display.width", 250); L = lambda *a: [(x[0], x[1], x[2] / 100, x[3] if len(x) > 3 else 1) for x in a]
S = {"call 30": L((1, 1, 30)), "put spread 25/10": L((-1, -1, 25), (1, -1, 10)), "put spread 35/10": L((-1, -1, 35), (1, -1, 10)), "put spread 35/20": L((-1, -1, 35), (1, -1, 20)), "put spread 50/25": L((-1, -1, 50), (1, -1, 25)), "put spread 15/5": L((-1, -1, 15), (1, -1, 5)), "put spread 10/3": L((-1, -1, 10), (1, -1, 3)),
     "call spread 50/20": L((1, 1, 50), (-1, 1, 20)), "call spread 35/10": L((1, 1, 35), (-1, 1, 10)), "risk reversal 25/30/10": L((1, 1, 25), (-1, -1, 30), (1, -1, 10)), "risk reversal 35/20/5": L((1, 1, 35), (-1, -1, 20), (1, -1, 5))}
f = Path("data/real_shapes.parquet"); H = 10; PNL = [f"pnl{h}" for h in range(1, H + 1)]
P = real_shapes(S, f, ("SPY", "QQQ")); B = Book(); D = pd.read_parquet("data/gate_scores.parquet"); sc = scores(D, "v1", B.dates); yr = B.yr; call = {}
R = {k: g.drop_duplicates("date").set_index("date").reindex(B.dates) for k, g in P.groupby(["sym", "struct", "bucket"])}; rows = []; okr = (B.dates >= "2011-01-01") & (B.dates <= "2022-12-31")
for nm, legs in S.items():
    credit = nm.startswith("put spread"); rr = nm.startswith("risk"); ex = [(tp, sl, tm, 1) for tp in ((.25, .5, .75, .9) if credit else (.25, .5, 1.) if not rr else (.05, .1, .2)) for sl in ((1., 2., INF) if credit else (.5, INF) if not rr else (.1, INF)) for tm in (5, 10)]; G = np.array(ex, float); one = np.ones(len(G), int)
    for dte, bk in ((7, "w1"), (14, "w2")):
        for q in (0., .5):
            m = r = 0; a, x = [], []; am = []
            for s in B.T:
                V, E, ML, MG, K = B.T[s].paths(legs, dte, H=H); u = np.nan_to_num(E if credit else ML if rr else -E); Rm, Xm = barriers(V, u, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), .1 if credit else .02, one); ok = (sc[s] >= q) & (yr >= 1998); m = m + streams(V[:, :, 3].astype(float), Rm.astype(float), Xm.astype(np.int64), ML, ok, 5) / 10; am.append(Rm[ok] / ML[ok, None])
                p = R[s, nm, bk]; C = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); cr = p.entry.to_numpy(float); u = np.nan_to_num(np.abs(cr) if credit else ml); Z = np.repeat(C[:, :, None], 4, 2).astype(np.float32); Rr, Xr = barriers(Z, u, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), 0., one); ok = (sc[s] >= q) & okr & np.isfinite(ml); r = r + streams(C, Rr.astype(float), Xr.astype(np.int64), np.where(np.isfinite(ml), ml, 1.), ok, 5) / 10; a.append(Rr[ok] / ml[ok, None]); x.append(Xr[ok])
            a, x = np.vstack(a), np.vstack(x).astype(float); x[x == 0] = np.nan; e = (yr >= 1998) & (yr <= 2010); l = yr >= 2011; se, sl_, srr = sr(m[e]), sr(m[l]), sr(r[l])
            for g in range(len(G)): rows.append((nm, dte, q, *G[g][:3], se[g], sl_[g], srr[g], 100 * np.nanmean(a[:, g] > 0), 100 * np.nanmean(a[:, g]), np.nanmean(x[:, g]), 25200 * r[l, g].mean(), 100 * r[l, g].min(), 100 * m[:, g].min())); call[nm, dte, q, g] = r[l, g], m[yr >= 1998, g]
A = pd.DataFrame(rows, columns=["shape", "dte", "gate", "target", "stop", "max", "SR model 98-10", "SR model 11-22", "SR REAL 11-22", "win%", "avg % of risk", "held", "mean/yr% full", "worst day% real", "worst day% model"]); A["g"] = A.groupby(["shape", "dte", "gate"]).cumcount(); A.to_parquet("data/shapes.parquet")
b = A.sort_values("SR model 98-10", ascending=False).drop_duplicates(["shape", "dte", "gate"]).sort_values(["gate", "SR model 98-10"], ascending=False); base = call["call 30", 7, .5, 1]; b["corr with calls"] = [np.corrcoef(call[k.shape_, k.dte, k.gate, k.g][0], base[0])[0, 1] for k in b.rename(columns={"shape": "shape_"}).itertuples()]; print("Exit chosen on model 1998-2010, per shape"); print(b.drop(columns="g").round(2).to_string(index=False))
print("\nAll put spreads with the gate, 7 days, real quotes: Sharpe | win%"); c = A[A["shape"].str.startswith("put") & (A.gate == .5) & (A.dte == 7)]; print(c.assign(v=c["SR REAL 11-22"].round(2).astype(str) + " | " + c["win%"].round(0).astype(int).astype(str) + " | " + c["avg % of risk"].round(1).astype(str)).pivot_table(index=["shape", "stop", "max"], columns="target", values="v", aggfunc="first").to_string())
