"""Does the engine's predicted edge line up with what real trades earned? Leave-one-year-out scenarios, 2008-2022, today's costs, full spread."""
import time, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.costs import spread_table
from optedge.backtest.evaluate import load_panel
from optedge.data import chains
from optedge.models.analog import build_library
from optedge.models.score import score_panel
KEEP = ["long_call_50","long_call_35","long_call_25","put_credit_40_20","put_credit_30_15","put_credit_20_10","call_debit_50_25","long_put_50","long_put_35","put_debit_50_25","call_credit_30_15","iron_condor_20_10","straddle"]
L = build_library(); t0 = time.time(); out = []
for sym in ("SPY", "QQQ"):
    P = load_panel([sym], "_modern", config.VALID_END); P = P[P.struct.isin(KEEP) & P.bucket.isin(["w2", "m1", "w1"])].reset_index(drop=True); ch = chains.load(sym); Z = np.load(f"data/smile_{sym}.npy"); tab = spread_table(sym)
    a = score_panel(P, sym, ch, Z, L, tab, h=5, mode="loyo"); b = score_panel(P, sym, ch, Z, L, tab, h=5, mode="loyo", flat=True)[["ev", "growth"]].add_suffix("_flat"); out.append(pd.concat([P, a, b], axis=1))
D = pd.concat(out, ignore_index=True); D["r"] = (D.pnl5 / D.maxloss).clip(-1.2, 8); D = D.dropna(subset=["ev", "r"]); D.to_parquet("data/ev_dev.parquet"); print(f"scored {len(D):,} trades in {time.time() - t0:.0f}s")
D["era"] = np.select([D.date <= "2013-12-31", D.date <= "2018-12-31"], ["08-13", "14-18"], "19-22"); D["sr"] = D.ev / D.esd
print("\npredicted vs realised mean return on risk, by predicted-edge decile (EV / risk):"); D["q"] = pd.qcut(D.sr.rank(method="first"), 10, labels=False)
print(pd.concat([D.groupby("q").agg(pred=("ev", "mean"), real=("r", "mean"), n=("r", "size")), D.pivot_table(index="q", columns="era", values="r")], axis=1).mul({"pred": 100, "real": 100, "n": 1, "08-13": 100, "14-18": 100, "19-22": 100}).round(1).T.to_string())
print("\nwithin each structure: correlation of predicted edge with realised return, state-conditional vs flat scenarios"); rows = []
for (s, b), g in D[D.bucket == "w2"].groupby(["struct", "bucket"]):
    o = {"structure": s, "pred%": 100 * g.ev.mean(), "real%": 100 * g.r.mean()}
    for e, k in g.groupby("era"): o[e] = np.corrcoef(k.sr.rank(), k.r.rank())[0, 1]
    o["all"], o["flat scen."] = np.corrcoef(g.sr.rank(), g.r.rank())[0, 1], np.corrcoef((g.ev_flat).rank(), g.r.rank())[0, 1]; t = g[g.sr >= g.sr.quantile(.8)]; o["top 20% real%"], o["rest real%"] = 100 * t.r.mean(), 100 * g[g.sr < g.sr.quantile(.8)].r.mean(); rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("\nbest trade of each day by predicted growth (one trade per ETF per day):"); rows = []
for nm, col, sel in (("engine", "growth", D.ev > 0), ("flat scenarios", "growth_flat", D.ev_flat > 0)):
    g = D[sel].sort_values(col).groupby(["date", "sym"]).tail(1); f = lambda x: f"{100 * x.mean():+.1f}% (SR {x.mean() / x.std() * np.sqrt(50.4):+.2f}, n{len(x)})"
    rows.append({"picker": nm, **{e: f(k.r) for e, k in g.groupby("era")}, "all": f(g.r)}); print(nm, (g.struct + " " + g.bucket).value_counts(normalize=True).head(7).round(2).to_dict())
print(pd.DataFrame(rows).to_string(index=False))
