"""Round three, idea 1: does the weekday of entry matter? Options are said to lose too much time value over weekends, which would hurt calls bought on Fridays and help spreads sold then.
Real quotes 2011-2022 for the trades as they are, plus the marks of each session split by weekday."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *
pd.set_option("display.width", 230); t0 = time.time()
B = Book(); sc, d = pd.read_pickle("data/score_final.pkl"); R = panels(dates=B.dates); D = B.dates; dow = D.dayofweek.to_numpy(); DAY = ["Mon", "Tue", "Wed", "Thu", "Fri"]; print(f"{time.time() - t0:.0f}s")
gap = np.r_[(D[1:] - D[:-1]).days, 1]                       # calendar days until the next session: 3 over a weekend, 4 with a holiday
rows, marks = [], []
for s in ("SPY", "QQQ"):
    for kind, key, ex in (("calls", (s, "call_20", "w3"), (.5, .6, 5, 1)), ("spreads", (s, "ps_10_3", "w1"), (.9, 2., 10, 1))):
        p = R[key]; V = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = ml if kind == "calls" else np.abs(p.entry.to_numpy(float)); G = np.array([[*ex, 1]], float)
        Rr, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), 0., np.ones(1, int)); r = Rr[:, 0] / ml
        ok = np.isfinite(r) & (D >= "2011-01-01") & (D <= "2022-12-23"); on = {"all days": ok, "strategy days": ok & ((sc[s] >= .5) if kind == "calls" else (sc[s] >= 0) & (sc[s] < .5))}
        for w, m in on.items():
            for k in range(5):
                x = r[m & (dow == k)]; rows.append((kind, w, s, DAY[k], len(x), 100 * x.mean(), 100 * x.std() / np.sqrt(len(x)), 100 * (x > 0).mean()))
        # first-session mark by the length of the gap that follows the entry
        f = V[:, 0] / ml
        for w, m in on.items():
            for g_, lab_ in ((1, "one night"), (3, "weekend"), (4, "long weekend")):
                x = f[m & np.isfinite(f) & (gap == g_)]; marks.append((kind, w, s, lab_, len(x), 100 * x.mean(), 100 * x.std() / np.sqrt(len(x))))
A = pd.DataFrame(rows, columns=["kind", "when", "sym", "day", "n", "avg%", "se", "win%"]); A["t"] = A["avg%"] / A.se
A["w"] = A.n * A["avg%"]; P = A.groupby(["kind", "when", "day"]).agg(n=("n", "sum"), w=("w", "sum")); P["avg%"] = P.w / P.n
print("average result per trade, % of the money at risk, SPY and QQQ together"); print(P["avg%"].unstack()[DAY].round(2).to_string()); print(A.pivot_table(index=["kind", "when", "sym"], columns="day", values="avg%")[DAY].round(2).to_string()); print("standard errors"); print(A.pivot_table(index=["kind", "when", "sym"], columns="day", values="se")[DAY].round(2).to_string())
M = pd.DataFrame(marks, columns=["kind", "when", "sym", "gap", "n", "first mark %", "se"]); print("\nresult at the first close after entry (includes the entry spread), by the gap that follows"); print(M.pivot_table(index=["kind", "when", "sym"], columns="gap", values="first mark %").round(2).to_string()); print(f"{time.time() - t0:.0f}s")
