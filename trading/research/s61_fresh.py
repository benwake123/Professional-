"""One rule: trade stress (panic or dip) only while it is fresh. Is the cutoff a plateau? Index data 1990-2022 and, for dips, the Russell 2000 and older S&P data."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import classify
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; cb = pd.read_parquet("data/cboe.parquet"); rows = []; ALL = {}
for s in ("SPX", "NDX", "RUT"):
    c = X[(X.sym == s) & (X.date >= "1989-01-01")].set_index("date").close.sort_index(); R = classify(c, cb.vix, cb.vix3m); iv = R.vix / 100 * np.sqrt(5 / 252) * {"SPX": 1, "NDX": 1.25, "RUT": 1.2}[s]; d = pd.DataFrame({"f": 100 * (c.shift(-5) / c - 1)}); d["y"] = d.f / 100 / iv
    st = R.state.isin(["panic", "dip"]); n = st.rolling(21).sum(); ALL[s] = (R, st, n, d); T = (R.index >= "1990-06-01")
    for k in (2, 3, 4, 5, 6, 7, 8, 10, 21):
        o = {"idx": s, "max stress days in 21": k}
        for nm, m in (("fresh", st & (n <= k) & T), ("stale", st & (n > k) & T)):
            g = d[m].dropna(); o[f"{nm} n"] = len(g); o[f"{nm} mean%"] = g.f.mean(); o[f"{nm} SR"] = g.y.mean() / g.y.std() * np.sqrt(50.4) if len(g) > 30 else np.nan
            if nm == "fresh": o.update({f"SR {a[2:]}-{b[2:]}": (lambda q: q.y.mean() / q.y.std() * np.sqrt(50.4))(d[a:b][m[a:b]].dropna()) for a, b in (("1990", "2007"), ("2008", "2013"), ("2014", "2018"), ("2019", "2022"))}); o["contrib SR"] = np.sqrt(len(g) / T.sum()) * o["fresh SR"]
        rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False))
R, st, n, d = ALL["SPX"]; m = st & (n <= 5) & (R.index >= "1990-06-01"); g = d[m].dropna(); e = g.f.groupby(g.index.year).agg(["mean", "size"]); print("\nS&P fresh-stress next-5-session mean % by year:"); print(e["mean"].round(1).to_dict()); print("years positive:", (e["mean"] > 0).sum(), "of", len(e), "| signal days per year:", round(len(g) / 32.6, 1))
