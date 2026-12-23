"""Freshness of panics and dips: fine age profile and robust counting (stress days in the last 21 sessions). Index data 1990-2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import classify
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; cb = pd.read_parquet("data/cboe.parquet"); E = (("1990", "2007"), ("2008", "2013"), ("2014", "2018"), ("2019", "2022")); rows = []
for s in ("SPX", "NDX"):
    c = X[(X.sym == s) & (X.date >= "1989-01-01")].set_index("date").close.sort_index(); R = classify(c, cb.vix, cb.vix3m); iv = R.vix / 100 * np.sqrt(5 / 252) * (1.25 if s == "NDX" else 1); d = pd.DataFrame({"f": 100 * (c.shift(-5) / c - 1)}); d["y"] = d.f / 100 / iv
    P = R.state == "panic"; run = P.groupby((~P).cumsum()).cumsum(); cnt = P.rolling(21).sum(); D = R.state == "dip"; drun = D.groupby((~D).cumsum()).cumsum(); dcnt = D.rolling(21).sum()
    tests = {"panic, day 1": P & (run == 1), "panic, day 2-3": P & run.between(2, 3), "panic, day 4-5": P & run.between(4, 5), "panic, day 6-10": P & run.between(6, 10), "panic, day 11+": P & (run > 10),
             "panic, 1-3 panic days in last 21": P & (cnt <= 3), "panic, 4-6 of last 21": P & cnt.between(4, 6), "panic, 7+ of last 21": P & (cnt >= 7), "fresh panic, uptrend": P & (cnt <= 3) & (R.trend > 0), "fresh panic, downtrend": P & (cnt <= 3) & (R.trend <= 0),
             "dip, day 1": D & (drun == 1), "dip, day 2+": D & (drun > 1), "dip, z -1 to -1.5": D & (R.z5 > -1.5), "dip, z < -1.5": D & (R.z5 <= -1.5), "dip, 1-3 of last 21": D & (dcnt <= 3), "dip, 4+ of last 21": D & (dcnt >= 4), "dip and VIX<20": D & (R.vix < 20), "dip and VIX>=20": D & (R.vix >= 20)}
    for lab, m in tests.items():
        o = {"idx": s, "slice": lab}
        for a, b in E: g = d[a:b][m[a:b]].dropna(); o[f"{a[2:]}-{b[2:]}"] = f"{g.f.mean():+.2f} SR{g.y.mean() / g.y.std() * np.sqrt(50.4):+.1f} n{len(g)}" if len(g) > 14 else "-"
        g = d[m].dropna(); o.update({"mean%": g.f.mean(), "sd%": g.f.std(), "SR": g.y.mean() / g.y.std() * np.sqrt(50.4), "worst%": g.f.min()}); rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False))
