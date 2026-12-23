"""State weights, and how much of the return is skill rather than market exposure. Development years, exits leave-one-year-out."""
import statsmodels.api as sm
from research.dev_common import *
base = Spec().size; rows = []; EQ = {}
for up in (0., .5, 1.):
    for stale in (0., .25, .5, 1.):
        r = .03; o, eq, L = show({"up": up, "stale": stale}, D0, Spec(risk=r, cap_total=.36, size={"panic": 1., "dip": 1., "stale": stale, "up": up})); k = .20 / (o["vol%"] / 100); o2, eq2, _ = show({"up size": up, "stale size": stale}, D0, Spec(risk=r * k, cap_total=.9, size={"panic": 1., "dip": 1., "stale": stale, "up": up})); rows.append({"up size": up, "stale size": stale, "risk for 20% vol": r * k, **{x: o2[x] for x in ("trades/yr", "win%", "avg r%", "CAGR%", "vol%", "Sharpe", "maxDD%", "worst", "SR 08-13", "SR 14-18", "SR 19-22")}}); EQ[(up, stale)] = eq2
print("every row scaled to the same 20% volatility"); print(pd.DataFrame(rows).round(3).to_string(index=False)); C = B.pivot(index="date", columns="sym", values="adj").reindex(dates).pct_change()
for k in ((1., .5), (.5, .5), (.5, .25), (0., .5)):
    r = EQ[k].pct_change(); m = r.notna() & C.QQQ.notna(); f = sm.OLS(r[m], sm.add_constant(C.loc[m, ["SPY", "QQQ"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 10}); print(f"up {k[0]}, stale {k[1]}: alpha {252 * 100 * f.params['const']:+.1f}%/yr (t {f.tvalues['const']:.2f}), beta SPY {f.params['SPY']:.2f} QQQ {f.params['QQQ']:.2f}, R2 {f.rsquared:.2f}, corr with QQQ {r[m].corr(C.QQQ[m]):.2f}")
