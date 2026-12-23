"""Does the probability engine add value as a filter or sizer on the final trades? Leave-one-year-out scenarios."""
from research.dev_common import *
from optedge.backtest.costs import spread_table
from optedge.data import chains
from optedge.models.analog import build_library
from optedge.models.score import score_panel
L0 = build_library(); parts = []
for s in ("SPY", "QQQ"):
    E = eligible(D0[D0.sym == s], Spec(syms=(s,))); a = score_panel(E, s, chains.load(s), np.load(f"data/smile_{s}.npy"), L0, spread_table(s), h=5, mode="loyo"); parts.append(pd.concat([E, a], axis=1))
E = pd.concat(parts, ignore_index=True).sort_values(["date", "sym"]).reset_index(drop=True); E["psr"] = E.ev / E.esd; E.to_parquet("data/final_dev.parquet"); ex = loyo_exit(E); r5 = E.V5
print("predicted vs realised, by state"); print(E.groupby("state").apply(lambda g: pd.Series({"n": len(g), "pred EV%": 100 * g.ev.mean(), "real%": 100 * g.V5.mean(), "pred win%": 100 * g.pwin.mean(), "real win%": 100 * (g.V5 > 0).mean(), "pred sd%": 100 * g.esd.mean(), "real sd%": 100 * g.V5.std(), "rank corr": g.psr.rank().corr(g.V5.rank())})).round(2).to_string())
E["q"] = E.groupby("state").psr.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"])); print("\nrealised mean % by predicted-edge tercile within state"); print((100 * E.pivot_table(index="state", columns="q", values="V5", observed=True)).round(1).to_string())
w = (E.pwin - (E.V5 > 0)); b = pd.cut(E.pwin, [0, .5, .55, .6, .65, .7, .75, .8, 1]); print("\ncalibration of the win probability shown to the user"); print(E.groupby(b, observed=True).apply(lambda g: pd.Series({"n": len(g), "pred": g.pwin.mean(), "real": (g.V5 > 0).mean()})).round(3).T.to_string())
rows = []
for nm, keep in {"no filter": E.ev > -9, "EV > 0": E.ev > 0, "EV/risk > 0.05": E.psr > .05, "EV/risk > 0.10": E.psr > .10}.items():
    k = keep.to_numpy(); e = E[k].reset_index(drop=True); eq, L = simulate(e, dates, Spec(risk=.048, cap_total=.6), ex[k]); rows.append({"filter": nm, "trades/yr": len(L) / (len(dates) / 252), "win%": 100 * (L.r > 0).mean(), "avg r%": 100 * L.r.mean(), **stats(eq), **{f"SR {a[2:]}-{b[2:]}": stats(eq, a, b)["Sharpe"] for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022"))}})
print("\n", pd.DataFrame(rows).round(2).to_string(index=False))
