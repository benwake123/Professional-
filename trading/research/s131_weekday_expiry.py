"""Weekday of entry against days to expiry: is it the weekday or the shorter expiry that a Monday entry happens to get? Also half-periods, model quotes 1998-2010 and the share's own move."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *
pd.set_option("display.width", 230); t0 = time.time(); DAY = ["Mon", "Tue", "Wed", "Thu", "Fri"]
B = Book(); sc, _ = pd.read_pickle("data/score_final.pkl"); R = panels(dates=B.dates); D = B.dates; dow = D.dayofweek.to_numpy(); yr = D.year.to_numpy()
print(sorted({(k[1], k[2]) for k in R if k[1].startswith("call")})); G = np.array([[.5, .6, 5, 1, 1]], float); ok0 = (D >= "2011-01-01") & (D <= "2022-12-23"); rows = []
def res(V, u, slip=0.): r, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), slip, np.ones(1, int)); return r[:, 0] / u
for s in ("SPY", "QQQ"):
    for b in sorted({k[2] for k in R if k[1] == "call_20"}):
        p = R[s, "call_20", b]; r = res(p[PNL].to_numpy(float), p.maxloss.to_numpy(float)); m = ok0 & np.isfinite(r)
        for k in range(5):
            i = m & (dow == k); dte = p.dte.to_numpy(float)[i]
            for v in np.unique(dte[np.isfinite(dte)]): x = r[i][dte == v]; rows.append((s, b, DAY[k], int(v), len(x), x.sum(), (x ** 2).sum()))
A = pd.DataFrame(rows, columns=["sym", "bucket", "day", "dte", "n", "sum", "sq"]); g = A.groupby(["day", "dte"])[["n", "sum", "sq"]].sum(); g = g[g.n >= 150]; g["avg%"] = 100 * g["sum"] / g.n; g["se"] = 100 * np.sqrt((g.sq / g.n - (g["sum"] / g.n) ** 2) / g.n)
print("20-delta calls on every day, real quotes 2011-2022, target 50% stop 60% five sessions: average % by weekday and days to expiry"); print(g["avg%"].unstack(0)[DAY].round(1).to_string()); print("standard error"); print(g.se.unstack(0)[DAY].round(1).to_string())
# half periods and model years for the traded bucket
out = []
for s in ("SPY", "QQQ"):
    p = R[s, "call_20", "w3"]; r = res(p[PNL].to_numpy(float), p.maxloss.to_numpy(float)); V4, E, ml, _, _ = B.T[s].paths(CALL_LEG(20), 21, H=10); q = res(V4[:, :, 3].astype(float), np.nan_to_num(ml), .02); px = B.ohlc[lab.INDEX[s]].close.reindex(D); f = (px.shift(-5) / px - 1).to_numpy()
    for nm, x, a, b in (("REAL 2011-16", r, 2011, 2016), ("REAL 2017-22", r, 2017, 2022), ("model 1998-04", q, 1998, 2004), ("model 2005-10", q, 2005, 2010), ("model 2011-22", q, 2011, 2022), ("index 5 days, bp", f * 100, 2011, 2022), ("index 5 days, bp, 98-10", f * 100, 1998, 2010)):
        m = (yr >= a) & (yr <= b) & np.isfinite(x); out.append((nm, s, *[100 * x[m & (dow == k)].mean() for k in range(5)]))
print(pd.DataFrame(out, columns=["period", "sym"] + DAY).round(1).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
