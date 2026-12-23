"""Do the new trades hold up on REAL quotes (2011-2022)? Close-only exits, because the archive has one quote a day. Model and real side by side, same days."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from optedge.backtest.fast import barriers
T, cb, vix, ohlc = lab.tapes(); F = {s: lab.features(s, ohlc, cb) for s in T}
hw = pd.read_parquet("data/hw.parquet"); hw = hw[hw.src == "real"]; pc = [f"pnl{h}" for h in range(1, 8)]
par = pd.concat([pd.read_parquet(f"data/panel_{s}_modern.parquet") for s in ("SPY", "QQQ")]); par = par[(par.date >= "2011-01-01") & (par.date <= "2022-12-31")]
def close_exit(V, u, tp, sl, tmax, hmin): Z = np.repeat(V[:, :, None], 4, axis=2).astype(np.float32); R, X = barriers(Z, u, np.array([tp]), np.array([sl]), np.array([tmax]), np.array([hmin]), .0, np.array([1])); return R[:, 0], X[:, 0]
CASES = [("pcs_10_3", "pcs_10_03", "w1", 7, "credit", .5, 99), ("pcs_10_3", "pcs_10_03", "w1", 7, "credit", .9, 1.), ("pcs_25_10", "pcs_25_10", "w1", 7, "credit", .5, 99), ("pcs_35_10", "pcs_35_10", "w1", 7, "credit", .25, 99), ("pcs_35_10", "pcs_35_10", "w2", 14, "credit", .5, 99), ("pcs_25_10", "pcs_25_10", "w2", 14, "credit", .5, 99), ("pcs_20_10", "pcs_20_10", "m1", 30, "credit", .5, 99), ("call_50", "long_call_50", "w2", 14, "debit", .25, 99), ("call_50", "long_call_50", "m1", 30, "debit", .25, 99), ("call_40", "long_call_35", "m1", 30, "debit", .25, 99), ("cds_60_30", "call_debit_60_30", "w2", 14, "debit", .25, 99)]
rows = []
for mine, theirs, bk, dte, kind, tp, sl in CASES:
    D = hw if theirs.startswith("pcs") else par; D = D[(D.struct == theirs) & (D.bucket == bk)]; P = []
    for s in T:
        d = D[D.sym == s].drop_duplicates("date").set_index("date"); V, E, ML, MG, K = T[s].paths(S[mine][2], dte); u = E if kind == "credit" else -E; r, x = close_exit(V[:, :, 3], u, tp, sl, 7, 1); m = pd.DataFrame({"model": r / ML, "mhold": x, "credit_m": E / ML}, index=T[s].dates)
        vv = d[pc].to_numpy(); ur = d.entry.to_numpy() if kind == "credit" else -d.entry.to_numpy(); rr, xr = close_exit(vv, ur, tp, sl, 7, 1); a = pd.DataFrame({"real": rr / d.maxloss.to_numpy(), "rhold": xr, "credit_r": d.entry / d.maxloss}, index=d.index); j = m.join(a, how="inner").dropna(); j["state"] = F[s].state.reindex(j.index); P.append(j)
    J = pd.concat(P); J["g"] = J.state.replace({"panic": "fresh", "dip": "fresh"})
    for q, g in [("all", J)] + list(J.groupby("g")): rows.append({"trade": mine, "dte": dte, "tp": tp, "sl": sl, "state": q, "n": len(g), "corr": g.model.corr(g.real), "real avg%": 100 * g.real.mean(), "model avg%": 100 * g.model.mean(), "real win%": 100 * (g.real > 0).mean(), "model win%": 100 * (g.model > 0).mean(), "real entry/maxloss%": 100 * g.credit_r.mean(), "model": 100 * g.credit_m.mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
