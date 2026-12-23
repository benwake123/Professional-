"""Annualised Sharpe of every structure (5-day hold, full costs) next to simply holding the ETF, by regime. 2008-2022 only."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel

F = pd.read_parquet("data/feat_etf.parquet")
F = F[F.index.get_level_values(0) <= config.VALID_END]
P = load_panel(until=config.VALID_END)
P["r"] = (P.pnl5 / P.maxloss).clip(-1.5, 8)
b = P.drop_duplicates(["date", "sym"])[["date", "sym", "spot"]].sort_values(["sym", "date"])
b["fwd"] = b.groupby("sym").spot.shift(-5) / b.spot - 1
b["ma200"] = b.groupby("sym").spot.transform(lambda s: s.rolling(200, min_periods=120).mean())
b["up"] = b.spot > b.ma200
m = F.reset_index()[["date", "sym", "m_vix", "m_vix_ts"]]
print("m_vix_ts sample:", m.m_vix_ts.describe().round(3).to_dict())
b = b.merge(m, on=["date", "sym"], how="left")
P = P.merge(b[["date", "sym", "fwd", "up", "m_vix_ts"]], on=["date", "sym"], how="left")
A = np.sqrt(252 / 5)
sr = lambda x: np.nan if x.notna().sum() < 60 else x.mean() / x.std() * A
eras = {"08-13": ("2008", "2013-12-31"), "14-18": ("2014", "2018-12-31"), "19-22": ("2019", "2022-12-31"), "all": ("2008", "2022-12-31")}
for sym in config.ETFS:
    x = b[b.sym == sym]
    print(f"\n== {sym}: hold the ETF  " + "  ".join(f"{k} {sr(x[(x.date >= a) & (x.date <= z)].fwd):+.2f}" for k, (a, z) in eras.items())
          + f" | uptrend {sr(x[x.up].fwd):+.2f} downtrend {sr(x[~x.up].fwd):+.2f}")
    rows = []
    for (st, bk), g in P[P.sym == sym].groupby(["struct", "bucket"]):
        o = {"st": st, "bk": bk, **{k: sr(g[(g.date >= a) & (g.date <= z)].r) for k, (a, z) in eras.items()}}
        o.update(up=sr(g[g.up].r), down=sr(g[~g.up].r), mean=100 * g.r.mean())
        rows.append(o)
    print(pd.DataFrame(rows).sort_values("all", ascending=False).head(14).round(2).to_string(index=False))
