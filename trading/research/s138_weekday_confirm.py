"""Independent check of the weekday effect: IWM options 2008-2022 and SPY options 2008-2010 were not used to find it. Same split: index part and the rest, per night."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s133_intraday import *; from callgate import real_shapes; from optedge.data import chains; from scipy.stats import norm
import optedge.backtest.structures as st; from optedge.backtest.costs import modernize, spread_table; from callgate import by_session
pd.set_option("display.width", 230); NIGHT = ["Mon>Tue", "Tue>Wed", "Wed>Thu", "Thu>Fri", "Fri>Mon"]; t0 = time.time(); S_ = {"call_20": [(1, 1, .2, 1)], "call_30": [(1, 1, .3, 1)]}; bars = pd.read_parquet("data/bars.parquet"); res = []
def panel(s, a, b):
    st.STRUCTURES.update(S_); ch = chains.load(s, since=a); spot = bars.query("sym==@s").set_index("date").close; modernize(ch, spot, spread_table(s)); P = st.build_panel(ch, spot, structures=list(S_), buckets=("w2", "w3"), cross=1., commission=0., fees=.05, H=16, max_gap=40); P = P[(P.date >= a) & (P.date <= b)]; return pd.concat([by_session(g.reset_index(drop=True), ch, spot, S_[k]) for k, g in P.groupby("struct")])
class D_: pass
for s, a, b in (("IWM", "2008-01-02", "2022-12-31"), ("SPY", "2008-01-02", "2010-12-31")):
    Q = panel(s, a, b); D = bars.query("sym==@s").set_index("date").index; D = D[(D >= a) & (D <= "2022-12-31")]; B = D_(); B.dates = D; n = len(D); dow = D.dayofweek.to_numpy(); print(s, len(Q), f"{time.time() - t0:.0f}s", flush=True)
    import s133_intraday as si; si.minutes = lambda s, until: (D[:2], np.full((2, 390), np.nan))                      # no minute data needed here
    for (k, bk), g in Q.groupby(["struct", "bucket"]):
        a_, V, cost = si.prepare(B, g.drop_duplicates("date").set_index("date").reindex(D), s); S, T, iv, bid = a_["S"], a_["T"], a_["iv"], a_["bid"]
        for h in range(5):
            i = np.arange(n - h - 1); K = a_["K"][i]; v = iv[i, h]; t = T[i, h]; dl = norm.cdf(np.log(S[i, h] / K) / (v * np.sqrt(t)) + .5 * v * np.sqrt(t)); tot = (bid[i, h + 1] - bid[i, h]) / cost[i]; dr = dl * (S[i, h + 1] - S[i, h]) / cost[i]; gp = (D[i + h + 1] - D[i + h]).days; w = np.where(gp >= 3, 4, dow[i + h]); ok = np.isfinite(tot) & np.isfinite(dr) & (gp <= 4); res.append(pd.DataFrame({"what": f"{s} {k} {bk}", "day": i[ok] + h, "yr": D.year[i][ok], "night": w[ok], "index part": 100 * dr[ok], "rest": 100 * (tot - dr)[ok]}))
A = pd.concat(res); A["era"] = np.where(A.yr <= 2010, "2008-10", np.where(A.yr <= 2016, "2011-16", "2017-22")); q = A.groupby(["what", "era", "night", "day"])[["index part", "rest"]].mean().reset_index()
for c in ("rest", "index part"): g = q.groupby(["what", "era", "night"])[c]; m = g.mean().unstack().set_axis(NIGHT, axis=1); e = (g.std() / np.sqrt(g.count())).unstack().set_axis(NIGHT, axis=1); print(f"\n{c}: % of the premium per night"); print(m.round(2).to_string()); print("t-values" ); print((m / e).round(1).to_string())
g = q.groupby(["what", "night"])["rest"]; print("\nrest, all years: mean"); print(g.mean().unstack().set_axis(NIGHT, axis=1).round(2).to_string()); print("t"); print((g.mean() / g.std() * np.sqrt(g.count())).unstack().set_axis(NIGHT, axis=1).round(1).to_string()); print(f"{time.time() - t0:.0f}s")
