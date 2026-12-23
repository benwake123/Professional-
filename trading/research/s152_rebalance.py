"""Month-end rebalancing: funds with a fixed mix must buy what has lagged. Split of every month by whether stocks were behind or ahead of bonds (30-year Treasury / TLT) at the decision point. 1978-2022, basis points."""
import numpy as np, pandas as pd
from s144_bond_cycle import dur
pd.set_option("display.width", 230); Y = pd.read_parquet("data/r3_yields.parquet")[:"2022-12-31"]; X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= "2022-12-31"]; spx, ndx = (np.log(X[X.sym == s].set_index("date").close) for s in ("SPX", "NDX")); y = Y.DGS10.dropna(); b10 = (-dur(y.shift(), 10) * y.diff() / 100 + y.shift() / 100 / 252).fillna(0).cumsum()
D = spx.index[(spx.index >= "1978-01-01")]; s, n, b = spx.reindex(D), ndx.reindex(D), b10.reindex(D).ffill(); e = np.flatnonzero(np.r_[D.month[1:] != D.month[:-1], False]); rows = []
for a, z in zip(e[:-1], e[1:]):
    for k in (5, 4, 3):
        i = z - k
        if i > a + 3 and z + 5 < len(D): rows.append((D[z], k, (s.iloc[i] - s.iloc[a]) - (b.iloc[i] - b.iloc[a]), *[1e4 * (v.iloc[q] - v.iloc[p]) for v in (s, n, b) for p, q in ((i, z), (i, z + 1), (z, z + 5))]))
G = pd.DataFrame(rows, columns=["month", "k", "rel", "S to end", "S to end+1", "S next 5", "N to end", "N to end+1", "N next 5", "B to end", "B to end+1", "B next 5"]); G["era"] = pd.cut(G.month.dt.year, [1977, 1989, 1999, 2010, 2022], labels=["1978-89", "1990-99", "2000-10", "2011-22"]); G["side"] = np.where(G.rel < -.02, "behind by >2%", np.where(G.rel > .02, "ahead by >2%", "close"))
for k in (5, 3):
    q = G[G.k == k]; print(f"\ndecided {k} sessions before the last close"); c = ["S to end", "S to end+1", "S next 5", "N to end", "N to end+1", "B to end", "B next 5"]; m = q.groupby("side")[c].mean().round(0); m["n"] = q.groupby("side").size(); print("all years"); print(m.to_string()); print("t-values"); print((q.groupby("side")[c].mean() / q.groupby("side")[c].sem()).round(1).to_string()); print("S&P to month-end by era:"); print(q.pivot_table(index="side", columns="era", values="S to end", aggfunc=["mean", "count"], observed=True).round(0).to_string()); print("bonds, first 5 sessions of the next month, by era:"); print(q.pivot_table(index="side", columns="era", values="B next 5", aggfunc="mean", observed=True).round(0).to_string())
# placebo: the same rule in the middle of the month
r = []
for m in (10, 13, 16):
    t = []
    for a, z in zip(e[:-1], e[1:]):
        i = a + m - 5
        if i > a and a + m < z - 3: rel = (s.iloc[i] - s.iloc[a]) - (b.iloc[i] - b.iloc[a]); t.append((rel, 1e4 * (s.iloc[a + m] - s.iloc[i])))
    t = pd.DataFrame(t, columns=["rel", "x"]); r.append((f"sessions {m - 5} to {m} of the month", t.x[t.rel < -.02].mean(), t.x[t.rel < -.02].mean() / t.x[t.rel < -.02].sem(), t.x[t.rel > .02].mean(), (t.rel < -.02).sum()))
print("\nplacebo, S&P after the same signal in mid-month"); print(pd.DataFrame(r, columns=["window", "stocks behind", "t", "stocks ahead", "n"]).round(1).to_string(index=False))
