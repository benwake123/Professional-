"""Annualised Sharpe of every structure at TODAY's costs, by era and hold length. 2008-2022 only."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel
P = load_panel(tag="_modern", until=config.VALID_END)
eras = {"08-13": ("2008", "2013-12-31"), "14-18": ("2014", "2018-12-31"), "19-22": ("2019", "2022-12-31"), "all": ("2008", "2022-12-31")}
def sr(x, h): return np.nan if x.notna().sum() < 60 else x.mean() / x.std() * np.sqrt(252 / h)
for sym in config.ETFS:
    x = P[P.sym == sym].drop_duplicates("date").sort_values("date"); f = x.set_index("date").spot; fw = f.shift(-5) / f - 1
    print(f"\n== {sym}: hold the ETF  " + "  ".join(f"{k} {sr(fw[a:z], 5):+.2f}" for k, (a, z) in eras.items())); rows = []
    for (st, bk), g in P[P.sym == sym].groupby(["struct", "bucket"]):
        r = {h: (g[f"pnl{h}"] / g.maxloss).clip(-1.5, 8) for h in (3, 5)}
        rows.append({"st": st, "bk": bk, **{k: sr(r[5][(g.date >= a) & (g.date <= z)], 5) for k, (a, z) in eras.items()}, "3-day all": sr(r[3], 3), "mean%": 100 * r[5].mean(), "win%": 100 * (r[5] > 0).mean()})
    D = pd.DataFrame(rows).sort_values("all", ascending=False); print(pd.concat([D.head(20), D.tail(4)]).round(2).to_string(index=False))
