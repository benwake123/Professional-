"""What does one more night of holding earn, by weekday? Change of the mark from one close to the next, % of the premium (calls) or of the credit (spreads), real quotes 2011-2022, both ETFs, all entries."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *
pd.set_option("display.width", 230); t0 = time.time(); NIGHT = ["Mon>Tue", "Tue>Wed", "Wed>Thu", "Thu>Fri", "Fri>Mon"]
B = Book(); R = panels(dates=B.dates); D = B.dates; dow = D.dayofweek.to_numpy(); yr = D.year.to_numpy(); n = len(D)
def nights(p, base, H=5):
    V = p[PNL].to_numpy(float); u = np.abs(p[base].to_numpy(float)); out = []
    for h in range(1, H):                                   # night from close h to close h+1 after entry (the first night carries the entry spread, so it is left out)
        i = np.arange(n - h - 1); x = (V[i, h] - V[i, h - 1]) / u[i]; q = dow[i + h]; g = (D[i + h + 1] - D[i + h]).days; w = np.where(g >= 3, 4, q); ok = np.isfinite(x) & (yr[i] >= 2011) & (yr[i] <= 2022) & ((g < 3) | (q == 4) | (g >= 4)); out.append(pd.DataFrame({"x": x[ok], "night": w[ok], "yr": yr[i][ok], "h": h}))
    return pd.concat(out)
rows = []
for st_, b, base in (("call_20", "w3", "maxloss"), ("call_30", "w3", "maxloss"), ("call_20", "w2", "maxloss"), ("call_20", "w1", "maxloss"), ("call_20", "m1", "maxloss"), ("ps_10_3", "w1", "entry"), ("ps_10_3", "w2", "entry"), ("ps_25_10", "w2", "entry")):
    for s in ("SPY", "QQQ"):
        if (s, st_, b) not in R: continue
        q = nights(R[s, st_, b], base)
        for k in range(5): x = q.x[q.night == k]; a, c = q.x[(q.night == k) & (q.yr <= 2016)], q.x[(q.night == k) & (q.yr > 2016)]; rows.append((st_ + " " + b, s, NIGHT[k], 100 * x.mean(), 100 * x.std() / np.sqrt(len(x) / 4), 100 * a.mean(), 100 * c.mean()))
A = pd.DataFrame(rows, columns=["trade", "sym", "night", "avg", "se", "11-16", "17-22"])
for c in ("avg", "se", "11-16", "17-22"): print(c); print(A.pivot_table(index=["trade", "sym"], columns="night", values=c, sort=False)[NIGHT].round(2).to_string())
x = []
for s in ("SPY", "QQQ"):
    px = pd.read_parquet("data/bars.parquet").query("sym==@s").set_index("date").close; r = 1e4 * px.pct_change().dropna(); g = r.index.to_series().diff().dt.days
    for a, b in ((1999, 2010), (2011, 2016), (2017, 2022)): m = (r.index.year >= a) & (r.index.year <= b); q = r[m]; k = np.where(g[m] >= 3, 4, q.index.dayofweek - 1); x.append((s, f"{a}-{b}", *[q[k == j].mean() for j in range(5)]))
print("the ETF itself, basis points a night+day"); print(pd.DataFrame(x, columns=["sym", "years"] + NIGHT).round(1).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
