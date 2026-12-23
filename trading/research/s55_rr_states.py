"""Bullish risk reversals, put spreads and calls by market state. 2008-2022, today's costs."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import classify
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; rows = []
for sym in ("SPY", "QQQ"):
    c = B[B.sym == sym].set_index("date").close; R = classify(c, cb.vix, cb.vix3m); P = pd.concat([pd.read_parquet(f"data/panel_{sym}_synth.parquet"), pd.read_parquet(f"data/panel_{sym}_modern.parquet").query("struct in ['put_credit_30_15','put_credit_20_10','put_credit_40_20','long_call_25']")], ignore_index=True)
    P = P[P.bucket.isin(["w2", "m1"])]; P["state"] = R.state.reindex(P.date).to_numpy(); P["r"] = (P.pnl5 / P.maxloss).clip(-1.5, 8); P["r3"] = (P.pnl3 / P.maxloss).clip(-1.5, 8); P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], [0, 1], 2)
    for (st, s, b), g in P.groupby(["state", "struct", "bucket"]):
        e = g.groupby("era").r.mean() * 100; rows.append({"sym": sym, "state": st, "structure": f"{s} {b}", "days": len(g), "eras": "/".join(f"{e.get(i, np.nan):+.0f}" for i in range(3)), "worst era": e.min(), "mean%": 100 * g.r.mean(), "SR5": g.r.mean() / g.r.std() * np.sqrt(50.4), "SR3": g.r3.mean() / g.r3.std() * np.sqrt(84), "5% tail": 100 * g.r.quantile(.05)})
T = pd.DataFrame(rows)
for st in ("panic", "dip", "up", "down"):
    for sym in ("SPY", "QQQ"): print(f"\n{sym} in state '{st}': best by 5-session Sharpe"); print(T[(T.state == st) & (T.sym == sym)].sort_values("SR5", ascending=False).head(7).drop(columns=["sym", "state"]).round(2).to_string(index=False))
