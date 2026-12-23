"""Exit MDP versus fixed holds, leave-one-year-out, on the shortlisted structures. 2008-2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.regime import FRESH_MAX, classify
from optedge.mdp.exit_policy import FEATURES, ExitMDP
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; parts = []
PICK = {"panic": ["bull_rr_25_30_10"], "dip": ["put_credit_35_10"], "stale": ["bull_rr_25_30_10"], "up": ["bull_rr_35_35_10", "long_call_35"]}
for s in ("SPY", "QQQ"):
    c = B[B.sym == s].set_index("date").close; R = classify(c, cb.vix, cb.vix3m, FRESH_MAX); P = pd.read_parquet(f"data/panel_{s}_synth.parquet"); P = P[(P.bucket == "w2") & (P.date >= "2008-06-01")]; P["state"] = R.state.reindex(P.date).to_numpy(); P = P[[a in PICK.get(b, []) for a, b in zip(P.struct, P.state)]].copy(); i = c.index.get_indexer(P.date); sd = np.log(c).diff().rolling(63).std().to_numpy()[i]; v = R.vix.to_numpy(); lc = np.log(c.to_numpy()); stt = R.state.to_numpy()
    for h in range(1, 8): j = np.minimum(i + h, len(c) - 1); P[f"V{h}"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8); P[f"m{h}"] = (lc[j] - lc[i]) / (sd * np.sqrt(5)); P[f"d{h}"] = np.log(v[j] / v[i]); P[f"s{h}"] = stt[j]
    parts.append(P)
D = pd.concat(parts, ignore_index=True); D = D.dropna(subset=["V3", "V4", "V5"]).reset_index(drop=True); g = lambda p, d=D: d[[f"{p}{h}" for h in range(1, 8)]].to_numpy(); A = lambda h: np.sqrt(252 / h); rows, coefs = [], []
for nm, st in (("fresh stress", ["panic", "dip"]), ("stale stress", ["stale"]), ("uptrend", ["up"]), ("all", ["panic", "dip", "stale", "up"])):
    d = D[D.state.isin(st)].reset_index(drop=True); V, M, X, S = (g(k, d) for k in ("V", "m", "d", "s")); o = {"trades in": nm, "n": len(d)}
    for h in (3, 4, 5): o[f"hold {h}: mean%"], o[f"hold {h}: SR"] = 100 * V[:, h - 1].mean(), V[:, h - 1].mean() / V[:, h - 1].std() * A(h)
    ex = np.zeros(len(d), int)
    for Y in range(2008, 2023):
        te = (d.date.dt.year == Y).to_numpy(); tr = ((d.date < pd.Timestamp(Y, 1, 1) - pd.Timedelta(days=14)) | (d.date > pd.Timestamp(Y, 12, 31) + pd.Timedelta(days=14))).to_numpy(); m = ExitMDP().fit(V[tr], M[tr], X[tr], S[tr]); ex[te] = m.exit_day(V[te], M[te], X[te], S[te]); coefs.append(m.coef[4]) if nm == "all" else None
    r = V[np.arange(len(d)), ex - 1]; o.update({"MDP: mean%": 100 * r.mean(), "MDP: SR": r.mean() / r.std() * np.sqrt(252 / ex.mean()), "avg days": ex.mean(), "exit early%": 100 * (ex < 5).mean()}); rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False)); print("\naverage day-4 'hold' value, coefficients (return on risk):", dict(zip(("const",) + FEATURES, np.mean(coefs, 0).round(3))))
