"""Fed-meeting cycle and month-end rebalancing flow on index data, three eras (1990-2007 never used before). No data after 2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import nw_t
X = pd.read_parquet("data/index_long.parquet"); X = X[(X.date <= config.VALID_END)]
C = X.pivot(index="date", columns="sym", values="close"); C = C[C.index >= "1990-01-01"]; C = C[C.SPX.notna()]
R = C[["SPX", "NDX", "RUT"]].pct_change()
y = pd.read_parquet("data/treasury.parquet")["10_year"].reindex(C.index).ffill() / 100
D = (1 - (1 + y / 2) ** -20) / y; bond = (-D * y.diff() + y.shift() / 252).fillna(0)
eras = {"90-07": ("1990", "2007-12-31"), "08-18": ("2008", "2018-12-31"), "19-22": ("2019", "2022-12-31")}
idx = C.index
def era(s, a, z): return s[(s.index >= a) & (s.index <= z)]

# 1) FOMC event time
f = pd.read_csv("optedge/data/fomc.csv", parse_dates=["date"]).date; pos = idx.searchsorted(f[f <= idx[-1]])
rel = pd.Series(np.nan, idx)
for k in range(-6, 7):
    p = pos + k; p = p[(p >= 0) & (p < len(idx))]; rel.iloc[p] = np.where(rel.iloc[p].isna() | (abs(k) < rel.iloc[p].abs()), k, rel.iloc[p])
print("1) mean daily return (bp) by trading day relative to a scheduled Fed decision")
print(pd.DataFrame({f"{s} {e}": 1e4 * era(R[s], a, z).groupby(era(rel, a, z)).mean() for s in ("SPX", "NDX") for e, (a, z) in eras.items()}).round(0).to_string())
print("other days:", {f"{s} {e}": round(1e4 * era(R[s], a, z)[era(rel, a, z).isna()].mean(), 1) for s in ("SPX", "NDX") for e, (a, z) in eras.items()})

# 2) month-end rebalancing: stocks minus bonds month-to-date, known at the close k sessions before month end
mth = idx.to_period("M"); left = pd.Series(1, idx).groupby(mth).transform(lambda s: s[::-1].cumsum()[::-1]) - 1; nth = pd.Series(1, idx).groupby(mth).cumsum()
mtd = lambda r: (1 + r).groupby(mth).cumprod() - 1
print("\n2) t-stat / slope: later return on month-to-date stock-minus-bond return, and mean return when stocks led / lagged")
rows = []
for s in ("SPX", "NDX", "RUT"):
    sig = mtd(R[s].fillna(0)) - mtd(bond)
    for k in (6, 5, 4):
        d0 = idx[(left == k).to_numpy()]
        for nm, h0, h1 in (("into month end", 0, k), ("first 3 days after", k, k + 3), ("whole week", 0, 5)):
            p = idx.get_indexer(d0); ok = p + h1 < len(idx); fw = pd.Series(C[s].to_numpy()[p[ok] + h1] / C[s].to_numpy()[p[ok] + h0] - 1, d0[ok]); sg = sig.reindex(d0[ok])
            o = {"idx": s, "enter": f"-{k}", "window": nm}
            for e, (a, z) in eras.items():
                u, v = era(sg, a, z), era(fw, a, z); u, v = u[v.notna()], v.dropna()
                c = np.corrcoef(u, v)[0, 1]; o[e] = f"corr {c:+.2f} (t {c * np.sqrt((len(u) - 2) / (1 - c * c)):+.1f}) led {100 * v[u > .01].mean():+.2f} lag {100 * v[u < -.01].mean():+.2f}"
            rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
