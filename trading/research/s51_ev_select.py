"""Selection rules on top of the engine: rank by predicted return per unit of risk, require a minimum, restrict to liquid structures. Dev years only."""
import numpy as np, pandas as pd
D = pd.read_parquet("data/ev_dev.parquet"); D["sr"] = D.ev / D.esd; D["srf"] = D.ev_flat / D.esd
D["era"] = np.select([D.date <= "2013-12-31", D.date <= "2018-12-31"], ["08-13", "14-18"], "19-22"); A = np.sqrt(50.4)
f = lambda x: "-" if len(x) < 25 else f"{100 * x.mean():+.1f}% SR{x.mean() / x.std() * A:+.2f} n{len(x)}"
calls, puts = ["long_call_50", "long_call_35", "long_call_25"], ["put_credit_40_20", "put_credit_30_15", "put_credit_20_10"]
menus = {"calls+put spreads": calls + puts, "calls": calls, "put spreads": puts, "everything": list(D.struct.unique())}
rows = []
for mn, S in menus.items():
    for syms in (["SPY", "QQQ"],):
        base = D[D.struct.isin(S) & D.sym.isin(syms) & D.bucket.isin(["w2", "m1"])]
        for score in ("sr", "srf"):
            g = base.sort_values(score).groupby(["date", "sym"]).tail(1)
            for lo in (0.0, .05, .10, .15, .20):
                k = g[g[score] > lo]; day = k.groupby("date").r.mean(); e = pd.Series(np.select([day.index <= pd.Timestamp("2013-12-31"), day.index <= pd.Timestamp("2018-12-31")], ["08-13", "14-18"], "19-22"), day.index)
                rows.append({"menu": mn, "scenarios": "state" if score == "sr" else "flat", "min pred SR/trade": lo, "% of days": round(100 * len(day) / D.date.nunique()), **{x: f(day[e == x]) for x in ("08-13", "14-18", "19-22")}, "all": f(day), "year SR": round(day.mean() / day.std() * np.sqrt(50.4 * len(day) / D.date.nunique()), 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("\nhow the predicted SR relates to realised SR for calls (w2+m1, both ETFs), by bucket of predicted SR"); c = D[D.struct.isin(calls + puts) & D.bucket.isin(["w2", "m1"])]; c["b"] = pd.cut(c.sr, [-9, 0, .03, .06, .09, .12, .16, .22, 9])
print(c.assign(kind=np.where(c.struct.isin(calls), "calls", "put spreads")).groupby(["kind", "b"], observed=True).apply(lambda x: pd.Series({"n": len(x), "pred SR/trade": x.sr.mean(), "real SR/trade": x.r.mean() / x.r.std(), "real mean%": 100 * x.r.mean()})).round(3).to_string())
