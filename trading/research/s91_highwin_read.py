"""Reads s90: win rate and average result per structure, expiry, state and exit rule, in four eras. A cell must be positive in all four to count."""
import numpy as np, pandas as pd
pd.set_option("display.width", 250); D = pd.read_parquet("data/hw.parquet"); D = D.dropna(subset=["pnl3", "pnl4", "pnl5"]); g = D.state.map({"panic": "fresh", "dip": "fresh", "up": "up", "stale": "stale", "down": "down"}); D["grp"] = g
credit = D.entry.clip(lower=.01); V = D[["pnl3", "pnl4", "pnl5"]].to_numpy()
def tp(x):                                                           # from day 3: leave as soon as the profit reaches x of the credit, else day 5
    hit = V >= x * credit.to_numpy()[:, None]; hit[:, 2] = True; return V[np.arange(len(V)), hit.argmax(1)]
D["x5"], D["tp0"], D["tp25"] = V[:, 2], tp(1e-9), tp(.25); eras = ["91-00", "01-10", "11-16", "17-22"]
rows = []
for (s, b, q), x in D.groupby(["struct", "bucket", "grp"]):
    for e in ("x5", "tp0", "tp25"):
        r = (x[e] / x.maxloss).clip(-1.05, 3); m = r.groupby(x.era).mean().reindex(eras); d = r.groupby(x.date).mean(); rows.append({"struct": s, "bk": b, "state": q, "exit": e, "n": len(x), "win%": 100 * (x[e] > 0).mean(), "avg%": 100 * r.mean(), "SR": d.mean() / d.std() * np.sqrt(50.4), "worst era%": 100 * m.min(), **{k: 100 * v for k, v in m.items()}, "avg win%": 100 * r[r > 0].mean(), "avg loss%": 100 * r[r <= 0].mean()})
T = pd.DataFrame(rows); T.to_parquet("data/hw_table.parquet"); f = lambda t, n: print(t.head(n).round(1).to_string(index=False))
for q in ("fresh", "up", "stale", "down"):
    t = T[T.state == q]; print(f"\n== {q}: {len(t)} cells, {100 * (t['worst era%'] > 0).mean():.0f}% positive in every era. Best by Sharpe"); f(t.sort_values("SR", ascending=False), 10); h = t[(t["win%"] >= 85)]; print(f"-- winning at least 85%: {len(h)} cells"); f(h.sort_values("SR", ascending=False), 8)
