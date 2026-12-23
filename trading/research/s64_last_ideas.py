"""(1) Relative implied vol between ETFs, market-neutral. (2) Premium selling in uptrends only when options are rich. 2008-2022, today's costs."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel
from optedge.features.regime import classify
F = pd.read_parquet("data/feat_etf.parquet"); F = F[F.index.get_level_values(0) <= config.VALID_END]
P = load_panel(tag="_modern", until=config.VALID_END); P["r"] = P.pnl5 / P.maxloss; P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], ["08-13", "14-18"], "19-22"); A = np.sqrt(50.4)
S = P[(P.struct == "straddle")].pivot_table(index="date", columns=["bucket", "sym"], values="r"); I = P[P.struct == "iron_fly_50_20"].pivot_table(index="date", columns=["bucket", "sym"], values=["pnl5", "maxloss", "mid0"])
iv = F["atm_30"].unstack(); hv = F["har"].unstack() if "har" in F else None; print("\n1) relative vol: buy straddle in the cheap ETF, sell iron fly in the rich one (equal premium), z-score of log IV ratio vs its 63-day mean"); rows = []
for a, b in (("SPY", "QQQ"), ("SPY", "IWM"), ("QQQ", "IWM")):
    x = np.log(iv[a] / iv[b]); z = (x - x.rolling(63).mean()) / x.rolling(63).std(); nxt = (x.shift(-5) - x)
    for bk in ("m1", "w2"):
        for thr in (1., 1.5, 2.):
            L, H = z < -thr, z > thr; prem = -I[("mid0", bk)]; fly = lambda s: I[("pnl5", bk, s)] / prem[s]          # iron-fly P&L per unit of premium received
            r = pd.concat([(S[(bk, a)] + fly(b)).reindex(z.index)[L], (S[(bk, b)] + fly(a)).reindex(z.index)[H]]).dropna().sort_index(); e = lambda q: f"{100 * q.mean():+.1f}% SR{q.mean() / q.std() * A:+.2f} n{len(q)}"
            rows.append({"pair": f"{a}/{b}", "bucket": bk, "|z|>": thr, "ratio reverts": round(-np.corrcoef(z[L | H].dropna(), nxt.reindex(z[L | H].dropna().index).fillna(0))[0, 1], 2), "all": e(r), **{n: e(r[u:v]) for n, u, v in (("08-13", "2008", "2013"), ("14-18", "2014", "2018"), ("19-22", "2019", "2022"))}})
print(pd.DataFrame(rows).to_string(index=False))
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); st = pd.concat({s: classify(B[(B.sym == s) & (B.date <= config.VALID_END)].set_index("date").close, cb.vix, cb.vix3m).state for s in ("SPY", "QQQ")}).rename("state"); st.index.names = ["sym", "date"]
Q = P[P.sym.isin(["SPY", "QQQ"]) & P.struct.isin(["put_credit_30_15", "put_credit_20_10", "iron_condor_20_10", "long_call_35"]) & P.bucket.isin(["w2", "m1"])].join(st, on=["sym", "date"]); Q = Q[Q.state == "up"]
vr = (np.log(F["atm_30"]) - .5 * np.log(F["har"] * (252 if F["har"].median() < .01 else 1))).rename("rich") if "har" in F else F["vrp"].rename("rich"); Q = Q.join(vr, on=["date", "sym"]).join(cb.vvix.rename("vvix"), on="date"); Q["vvq"] = Q.vvix.rank(pct=True)
print("\n2) uptrend, by richness of options (implied / forecast vol), quintiles: mean % by era, Sharpe while in state"); rows = []
for k, lab in (("rich", "implied/forecast"), ("vvix", "VVIX")):
    for (s, b), g in Q.groupby(["struct", "bucket"]):
        g = g.dropna(subset=[k, "r"]); q = pd.qcut(g[k], 5, labels=False); o = {"by": lab, "structure": f"{s} {b}"}
        for i in range(5): y = g[q == i]; m = y.groupby("era").r.mean() * 100; o[f"Q{i + 1}"] = "/".join(f"{m.get(e, np.nan):+.0f}" for e in ("08-13", "14-18", "19-22")) + f" {y.r.mean() / y.r.std() * A:+.1f}"
        rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
