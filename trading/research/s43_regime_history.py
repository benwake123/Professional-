"""Do the regime cells hold on index data the options research never saw? 1950-2007 out of sample, 2008-2022 in sample. Next-5-session returns."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import nw_t
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; cb = pd.read_parquet("data/cboe.parquet")
for s, start in (("SPX", "1950"), ("NDX", "1986"), ("RUT", "1988")):
    c = X[X.sym == s].set_index("date").close.sort_index(); l = np.log(c); sd = l.diff().rolling(63).std()
    d = pd.DataFrame({"f": 100 * (c.shift(-5) / c - 1), "tr": l - np.log(c.rolling(200).mean()), "z": l.diff(5) / (sd * np.sqrt(5)), "v": sd * np.sqrt(5) * 100}).dropna()
    vix = cb.vix.reindex(d.index); d["pan"] = np.log(vix / vix.rolling(63).mean()) > .20      # panic proxy available since 1990
    d["zf"] = d.f / d.v; T = d.tr > 0
    cells = {"all days": d.f > -99, "up + dip": T & (d.z < -1), "up + mid": T & d.z.between(-1, 1), "up + rip": T & (d.z > 1), "down + dip": ~T & (d.z < -1), "down + mid": ~T & d.z.between(-1, 1), "down + rip": ~T & (d.z > 1),
             "up + VIX panic (1990+)": T & d.pan, "down + VIX panic (1990+)": ~T & d.pan}
    rows = []
    for k, m in cells.items():
        o = {"cell": k}
        for a, b in (("1950", "1969"), ("1970", "1989"), ("1990", "2007"), ("2008", "2018"), ("2019", "2022")):
            g = d[a:b][m[a:b]]; o[f"{a[2:]}-{b[2:]}"] = "-" if len(g) < 30 else f"{g.f.mean():+.2f} (SR {g.zf.mean() / g.zf.std() * np.sqrt(50.4):+.1f}, n{len(g)})"
        rows.append(o)
    print(f"\n{s}: mean next-5-session % return (annualised Sharpe while in state, days)"); print(pd.DataFrame(rows).to_string(index=False))
