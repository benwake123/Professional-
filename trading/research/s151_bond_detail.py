"""Details of the bond cycle on yields 1980-2003 (before TLT options) and TLT 2004-2022: refunding months, the exact window, and what stocks did earlier in the month (rebalancing)."""
import numpy as np, pandas as pd
from s144_bond_cycle import dur
pd.set_option("display.width", 220); Y = pd.read_parquet("data/r3_yields.parquet")[:"2022-12-31"]; S = pd.read_parquet("data/index_long.parquet"); spx = S[S.sym == "SPX"].set_index("date").close
def path(k, n): y = Y[k].dropna(); r = -dur(y.shift(), n) * y.diff() / 100 + y.shift() / 100 / 252; return r.fillna(0).cumsum()
P = {"30-year 1980-2003": path("DGS30", 30)["1980":"2003-12-31"], "10-year 1980-2003": path("DGS10", 10)["1980":"2003-12-31"]}; A = pd.read_parquet("data/r3_assets.parquet"); t = A[(A.sym == "TLT") & (A.date <= "2022-12-31")].set_index("date").adj_close; P["TLT 2004-2022"] = np.log(t)["2004":]
def ends(p): D = p.index; return np.flatnonzero(np.r_[D.month[1:] != D.month[:-1], False])
rows = []
for nm, p in P.items():
    e = ends(p); D = p.index; v = p.to_numpy(); ref = D[e].month.isin([2, 5, 8, 11]); q = D[e].month.isin([3, 6, 9, 12])
    for w, a, b in (("last 5", 5, 0), ("last 3", 3, 0), ("first 5", 0, 5), ("first 8", 0, 8)):
        k = (e - a >= 0) & (e + b < len(v)); x = 1e4 * (v[e[k] + b] - v[e[k] - a]); r = ref[k]; z = q[k]; se = x.std() / np.sqrt(len(x)); rows.append((nm, w, x.mean(), x.mean() / se, x[r].mean(), x[z].mean(), x[~r & ~z].mean(), se * 3 ** .5))
print("bp; refunding months = Feb May Aug Nov, quarter ends = Mar Jun Sep Dec"); print(pd.DataFrame(rows, columns=["series", "window", "all", "t", "refunding", "quarter end", "other", "se of a group"]).round(1).to_string(index=False))
print("\none session at a time (0 = last session of the month), bp"); out = {}
for nm, p in P.items(): e = ends(p); r = 1e4 * p.diff().to_numpy(); out[nm] = [np.nanmean(r[(e + k)[(e + k >= 0) & (e + k < len(r))]]) for k in range(-9, 10)]
print(pd.DataFrame(out, index=range(-9, 10)).T.round(0).to_string())
print("\nrebalancing: last 5 sessions of the month by how stocks did against bonds in the month before that point (thirds)"); rows = []
for nm, p in P.items():
    s = np.log(spx.reindex(p.index).ffill()); D = p.index; e = ends(p); g = []
    for a, b in zip(e[:-1], e[1:]):
        i = b - 5
        if i > a: g.append(((s.iloc[i] - s.iloc[a]) - (p.iloc[i] - p.iloc[a]), 1e4 * (p.iloc[b] - p.iloc[i]), 1e4 * (s.iloc[b] - s.iloc[i]), 1e4 * (p.iloc[min(b + 5, len(p) - 1)] - p.iloc[b])))
    g = pd.DataFrame(g, columns=["rel", "bonds", "stocks", "bonds next 5"]); g["third"] = pd.qcut(g.rel, 3, labels=["stocks behind", "middle", "stocks ahead"]); o = g.groupby("third", observed=True)[["bonds", "stocks", "bonds next 5"]].mean().round(1); o.insert(0, "series", nm); rows.append(o)
print(pd.concat(rows).to_string())
