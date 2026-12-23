"""Inside a panic, is it better to wait for the VIX to turn? Index data 1990-2022 (1990-2007 never used for options). Next-5-session return."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import classify
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; cb = pd.read_parquet("data/cboe.parquet"); rows = []
for s in ("SPX", "NDX"):
    c = X[(X.sym == s) & (X.date >= "1989-01-01")].set_index("date").close.sort_index(); R = classify(c, cb.vix, cb.vix3m); v = R.vix; iv = v / 100 * np.sqrt(5 / 252) * (1.25 if s == "NDX" else 1); d = pd.DataFrame({"f": 100 * (c.shift(-5) / c - 1), "f3": 100 * (c.shift(-3) / c - 1)}); d["y"] = d.f / 100 / iv; P = R.state == "panic"; age = P.groupby((~P).cumsum()).cumsum()
    off = np.log(v / v.rolling(5).max()); r1 = np.log(c).diff(); r2 = np.log(c).diff(2)
    # same proxy for the whole sample so that 1990-2007 is comparable: VIX 22% above its 3-month mean
    P2 = np.log(v / v.rolling(63).mean()) > .2
    for nm, base in (("curve inverted / proxy", P), ("VIX > 3-month mean +22%", P2)):
        for lab, m in {"all": base, "VIX at 5-day high": base & (off > -.02), "VIX 2-10% off high": base & off.between(-.10, -.02), "VIX >10% off high": base & (off <= -.10), "VIX fell today": base & (v.diff() < 0), "VIX rose today": base & (v.diff() >= 0), "index up today": base & (r1 > 0), "index down today": base & (r1 <= 0), "first 3 days": P & (age <= 3) if base is P else base & False, "day 4+": P & (age > 3) if base is P else base & False}.items():
            if m.sum() < 50: continue
            o = {"idx": s, "panic def": nm, "when": lab}
            for a, b in (("1990", "2007"), ("2008", "2013"), ("2014", "2018"), ("2019", "2022")): g = d[a:b][m[a:b]].dropna(); o[f"{a[2:]}-{b[2:]}"] = f"{g.f.mean():+.2f} SR{g.y.mean() / g.y.std() * np.sqrt(50.4):+.1f} n{len(g)}" if len(g) > 20 else "-"
            g = d[m].dropna(); o["all SR"] = round(g.y.mean() / g.y.std() * np.sqrt(50.4), 2); o["sd%"] = round(g.f.std(), 1); o["worst"] = round(g.f.min(), 1); rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
