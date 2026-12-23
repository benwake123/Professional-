"""Why does the weekday matter? Splits each night's option result into the part from the index's move (delta) and the rest (time decay against realized swings, change of volatility).
The first part may be chance, the second is how options are priced over weekends. Real quotes 2011-2022, 20-delta calls three weeks out, held one to five sessions."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s133_intraday import *; from scipy.stats import norm
pd.set_option("display.width", 230); NIGHT = ["Mon>Tue", "Tue>Wed", "Wed>Thu", "Thu>Fri", "Fri>Mon"]; B = Book(); P = panels(dates=B.dates); D = B.dates; dow = D.dayofweek.to_numpy(); n = len(D); out = []
for st_, b in (("call_20", "w3"), ("call_30", "w3"), ("call_20", "w2")):
    for s in ("SPY", "QQQ"):
        a, V, cost = prepare(B, P[s, st_, b], s); S, T, iv, bid = a["S"], a["T"], a["iv"], a["bid"]
        for h in range(0, 5):
            i = np.arange(n - h - 1); K = a["K"][i]; v = iv[i, h]; t = T[i, h]; dl = norm.cdf(np.log(S[i, h] / K) / (v * np.sqrt(t)) + .5 * v * np.sqrt(t)); tot = (bid[i, h + 1] - bid[i, h]) / cost[i]; dr = dl * (S[i, h + 1] - S[i, h]) / cost[i]; g = (D[i + h + 1] - D[i + h]).days; w = np.where(g >= 3, 4, dow[i + h]); ok = np.isfinite(tot) & np.isfinite(dr) & (D.year[i] >= 2011) & (D.year[i] <= 2022) & (g <= 4)
            out.append(pd.DataFrame({"trade": st_ + " " + b, "sym": s, "day": i[ok] + h, "night": w[ok], "total": 100 * tot[ok], "index part": 100 * dr[ok], "rest": 100 * (tot - dr)[ok], "yr": D.year[i][ok]}))
A = pd.concat(out); q = A.groupby(["trade", "sym", "night", "day"])[["total", "index part", "rest"]].mean().reset_index(); q["yr"] = D.year.to_numpy()[q.day]
def tab(q, c): g = q.groupby(["trade", "sym", "night"])[c]; return (g.mean().unstack()).round(2).set_axis(NIGHT, axis=1), (g.std() / np.sqrt(g.count())).unstack().round(2).set_axis(NIGHT, axis=1)
for c in ("index part", "rest"):
    m, e = tab(q, c); print(f"\n{c}, % of the premium per night (one value per calendar night)"); print(m.to_string()); print("standard error"); print(e.to_string())
for a_, b_ in ((2011, 2016), (2017, 2022)): print(f"\nrest, {a_}-{b_}"); print(tab(q[(q.yr >= a_) & (q.yr <= b_)], "rest")[0].to_string())
# the weekday drift of the index over a longer time
X = pd.read_parquet("data/index_long.parquet"); r = []
for s in ("SPX", "NDX"):
    c = X[X.sym == s].set_index("date").close.sort_index(); x = 1e4 * c.pct_change().dropna(); g = x.index.to_series().diff().dt.days; w = np.where(g >= 3, 4, x.index.dayofweek - 1)
    for a_, b_ in ((1950, 1969), (1970, 1989), (1990, 1999), (2000, 2009), (2010, 2016), (2017, 2022)):
        m = (x.index.year >= a_) & (x.index.year <= b_)
        if m.sum() > 500: r.append((s, f"{a_}-{b_}", *[x[m & (w == k)].mean() for k in range(5)], x[m].std() / np.sqrt(m.sum() / 5)))
print("\nindex by night, basis points"); print(pd.DataFrame(r, columns=["index", "years"] + NIGHT + ["se"]).round(1).to_string(index=False))
