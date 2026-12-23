"""Do sector and asset-class ETFs bounce after their own dips in an uptrend, when the S&P is NOT under stress? 2004-2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import classify
B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; C = B.pivot(index="date", columns="sym", values="adj"); cb = pd.read_parquet("data/cboe.parquet"); idx = classify(C.SPY, cb.vix, cb.vix3m).state; rows, pool = [], []
for s in C.columns:
    c = C[s].dropna(); l = np.log(c); sd = l.diff().rolling(63).std(); z = l.diff(5) / (sd * np.sqrt(5)); up = c > c.rolling(200, min_periods=150).mean(); f = c.shift(-5) / c - 1; y = f / (sd * np.sqrt(5)); st = idx.reindex(c.index); m0 = up & (z < -1); calm = ~st.isin(["panic", "dip"]); o = {"etf": s}
    fr = m0.rolling(21).sum() <= 5
    for nm, m in (("own dip, index calm", m0 & calm & fr), ("own dip, index stressed", m0 & ~calm), ("all days", f.notna())):
        q = pd.DataFrame({"f": f, "y": y})[m].dropna(); o[f"{nm} n"] = len(q); o[f"{nm} mean%"] = 100 * q.f.mean(); o[f"{nm} SR"] = q.y.mean() / q.y.std() * np.sqrt(50.4) if len(q) > 40 else np.nan
        if nm == "own dip, index calm": pool.append(q.assign(etf=s))
    rows.append(o)
print(pd.DataFrame(rows).round(2).sort_values("own dip, index calm SR", ascending=False).to_string(index=False)); D = pd.concat(pool); sec = [x for x in ("XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY","XLRE","XLC","SMH","XBI","IBB","KRE","XRT","XHB","XOP","ITB") if x in C]
for nm, S in (("all sector ETFs", sec), ("everything", list(C.columns))):
    g = D[D.etf.isin(S)]; k = g.groupby(level=0).agg(f=("f", "mean"), y=("y", "mean"), n=("f", "size")); print(f"\n{nm}: pooled by day, own dip while S&P calm: days {len(k)}, mean {100 * k.f.mean():+.2f}%, by era", {f"{a}-{b}": f"{100 * k.f[a:b].mean():+.2f}% SR{k.y[a:b].mean() / k.y[a:b].std() * np.sqrt(50.4):+.2f}" for a, b in (("2004", "2007"), ("2008", "2013"), ("2014", "2018"), ("2019", "2022"))})
