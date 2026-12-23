"""Month-end, start-of-month and Fed-meeting windows traded with real option quotes and full costs, 2008-2022, next to the same structure on all other days."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel
P = load_panel(until=config.VALID_END); P = P[P.sym.isin(["SPY", "QQQ"])]
X = pd.read_parquet("data/index_long.parquet"); C = X[X.date <= config.VALID_END].pivot(index="date", columns="sym", values="close"); C = C[(C.index >= "2007-06-01") & C.SPX.notna()]; idx = C.index
y = pd.read_parquet("data/treasury.parquet")["10_year"].reindex(idx).ffill() / 100; D = (1 - (1 + y / 2) ** -20) / y
bond = (-D * y.diff() + y.shift() / 252).fillna(0); mth = idx.to_period("M")
left = pd.Series(1, idx).groupby(mth).transform(lambda s: s[::-1].cumsum()[::-1]) - 1
r = C.SPX.pct_change().fillna(0); rel = 100 * ((1 + r).groupby(mth).cumprod() - (1 + bond).groupby(mth).cumprod())
f = pd.read_csv("optedge/data/fomc.csv", parse_dates=["date"]).date; to = pd.Series(idx.searchsorted(f), f); nxt = pd.Series([to[to >= i].min() - i for i in range(len(idx))], idx)
sig = pd.DataFrame({"left": left, "rel": rel, "fomc": nxt})
P = P.merge(sig, left_on="date", right_index=True)
eras = {"08-13": ("2008", "2013-12-31"), "14-18": ("2014", "2018-12-31"), "19-22": ("2019", "2022-12-31")}
def show(tag, m, h):
    rows = []
    for st, bk in (("long_call_50", "w1"), ("long_call_35", "w1"), ("long_call_50", "w2"), ("long_call_35", "w2"), ("long_call_70", "w2"), ("put_credit_40_20", "w1"), ("long_put_50", "w2")):
        for s in ("SPY", "QQQ"):
            g = P[m & (P.struct == st) & (P.bucket == bk) & (P.sym == s)]; q = (g[f"pnl{h}"] / g.maxloss).clip(-1.5, 8); a = P[(P.struct == st) & (P.bucket == bk) & (P.sym == s)]; base = 100 * (a[f"pnl{h}"] / a.maxloss).clip(-1.5, 8).mean()
            o = {"structure": f"{s} {st} {bk}", "n": q.notna().sum(), **{e: 100 * q[(g.date >= a0) & (g.date <= z)].mean() for e, (a0, z) in eras.items()}, "all": 100 * q.mean(), "t": q.mean() / q.std() * np.sqrt(q.notna().sum()), "win%": 100 * (q > 0).mean(), "any day": base}
            rows.append(o)
    print(f"\n{tag} (exit after {h} sessions)"); print(pd.DataFrame(rows).round(1).to_string(index=False))
show("A) 6 sessions left, stocks lagged bonds", (P.left == 6) & (P.rel < 0), 6)
show("B) 6 sessions left, stocks led by >1%", (P.left == 6) & (P.rel > 1), 6)
show("C) last session of month, stocks led", (P.left == 0) & (P.rel > 0), 3)
show("D) 3 sessions before a Fed decision", P.fomc == 3, 3)
