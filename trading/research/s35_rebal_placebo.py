"""Can the month-end effect be explained away? Placebo dates, rank correlation, outlier removal, year by year. 1990-2022."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from optedge import config
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]
C = X.pivot(index="date", columns="sym", values="close"); C = C[(C.index >= "1990-01-01") & C.SPX.notna()]; idx = C.index
y = pd.read_parquet("data/treasury.parquet")["10_year"].reindex(idx).ffill() / 100; D = (1 - (1 + y / 2) ** -20) / y
bond = (-D * y.diff() + y.shift() / 252).fillna(0); mth = idx.to_period("M")
left = (pd.Series(1, idx).groupby(mth).transform(lambda s: s[::-1].cumsum()[::-1]) - 1).to_numpy(); nth = pd.Series(1, idx).groupby(mth).cumsum().to_numpy()
eras = {"90-07": ("1990", "2007-12-31"), "08-18": ("2008", "2018-12-31"), "19-22": ("2019", "2022-12-31")}
def rk(sg, fw, a, z):
    m = (sg.index >= a) & (sg.index <= z) & fw.notna() & sg.notna(); u, v = sg[m], fw[m]; r = spearmanr(u, v)[0]
    return f"{r:+.2f} (t {r * np.sqrt((len(u) - 2) / (1 - r * r)):+.1f})"
c = {s: C[s].to_numpy() for s in ("SPX", "NDX", "RUT")}
def fwd(s, h): return pd.Series(np.r_[c[s][h:] / c[s][:-h] - 1, np.full(h, np.nan)], idx)
print("A) PLACEBO: stock-minus-bond return over the previous ~15 sessions vs the next 6, by where in the month we stand (rank corr)")
rows = []
for s in ("SPX", "NDX"):
    r = pd.Series(c[s], idx).pct_change().fillna(0); w = 15
    rel = pd.Series(np.log1p(r).to_numpy() - np.log1p(bond).to_numpy(), idx).rolling(w).sum()
    for off in range(0, 21, 2):
        m = left == off; rows.append({"idx": s, "sessions left in month": off, **{e: rk(rel[m], fwd(s, 6)[m], a, z) for e, (a, z) in eras.items()}})
print(pd.DataFrame(rows).pivot(index="sessions left in month", columns="idx", values=list(eras)).swaplevel(axis=1).sort_index(axis=1).to_string())
print("\nB) month-to-date signal, 6 sessions left -> month end: full, without 2008/2020, winsorised, bonds removed")
for s in ("SPX", "NDX", "RUT"):
    r = pd.Series(c[s], idx).pct_change().fillna(0); mt = lambda q: (1 + q).groupby(mth).cumprod() - 1
    sig, only = mt(r) - mt(bond), mt(r); m = left == 6; f = fwd(s, 6)[m]; g = sig[m]; ok = ~np.isin(g.index.year, [2008, 2020])
    print(s, "| rank all:", {e: rk(g, f, a, z) for e, (a, z) in eras.items()}, "\n     ex 2008,2020:", {e: rk(g[ok], f[ok], a, z) for e, (a, z) in eras.items()}, "\n     stock leg only:", {e: rk(only[m], f, a, z) for e, (a, z) in eras.items()})
print("\nC) by year, SPX: average 6-session return into month end when stocks lagged (n), and first-3-day return next month when stocks led (n)")
r = pd.Series(c["SPX"], idx).pct_change().fillna(0); sig = (1 + r).groupby(mth).cumprod() - (1 + bond).groupby(mth).cumprod()
a_ = pd.DataFrame({"g": sig[left == 6], "f": fwd("SPX", 6)[left == 6]}); b_ = pd.DataFrame({"g": sig[left == 0], "f": fwd("SPX", 3)[left == 0]}).dropna()
o = pd.DataFrame({"lag->ME": 100 * a_[a_.g < 0].groupby(a_[a_.g < 0].index.year).f.mean(), "n1": a_[a_.g < 0].groupby(a_[a_.g < 0].index.year).size(), "led->TOM": 100 * b_[b_.g > 0].groupby(b_[b_.g > 0].index.year).f.mean(), "n2": b_[b_.g > 0].groupby(b_[b_.g > 0].index.year).size()}).round(2)
print(o.T.to_string()); print("years positive:", (o["lag->ME"] > 0).mean().round(2), (o["led->TOM"] > 0).mean().round(2))
