"""Everything the dashboard shows about the past and the odds, written to optedge/app/static/research.json. Uses the saved locked-test result; does not rerun it.

Three periods: 1991-2010 with option quotes rebuilt from a model (s74), 2011-2022 with real quotes (the design years), 2023-2025 with real quotes (unseen)."""
import json, re
from research.dev_common import *
import statsmodels.api as sm
from optedge.features.regime import FRESH_MAX, classify
from optedge.mdp.sizing import SizingMDP, simulate_goal
from optedge.pricing.montecarlo import bootstrap_paths
import yfinance as yf
RISK = .04; f = lambda x, n=2: None if x is None or not np.isfinite(x) else round(float(x), n)
A = pd.read_parquet("data/bars.parquet"); A = A[A.date <= config.HOLDOUT_END]; adj = A[A.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="adj")
START = pd.Timestamp("2011-01-01"); _, e1, L1 = show({}, D0, Spec(risk=RISK, cap_total=12 * RISK)); base = e1[:START].iloc[-1]; e1 = e1[START:] / base; L1 = L1[L1.entry >= START]
e2 = pd.read_parquet("data/holdout_equity.parquet").equity; L2 = pd.read_parquet("data/holdout_trades.parquet"); RB = pd.read_parquet("data/rebuilt_equity.parquet"); e0, L0 = RB.equity, pd.read_parquet("data/rebuilt_trades.parquet")
g = config.DATA / "sp500tr.parquet"
if not g.exists(): v = yf.Ticker("^SP500TR").history(start="1988-01-01", auto_adjust=False).Close; v.index = pd.DatetimeIndex(v.index).tz_localize(None).normalize(); v.to_frame("close").to_parquet(g)
IX = pd.read_parquet("data/index_long.parquet"); IX = IX[IX.date <= config.VALID_END]; C0 = pd.DataFrame({"SPY": pd.read_parquet(g).close.reindex(e0.index).ffill(), "QQQ": IX[IX.sym == "NDX"].set_index("date").close.reindex(e0.index).ffill()})   # S&P 500 with dividends, Nasdaq-100 without
eq = pd.concat([e0, e0.iloc[-1] * e1, e0.iloc[-1] * e1.iloc[-1] * e2]); R0 = C0.pct_change(); R1 = adj.reindex(eq.index[eq.index >= C0.index[-1]]).ffill().pct_change().iloc[1:]; C = (1 + pd.concat([R0, R1]).fillna(0)).cumprod(); assert len(C) == len(eq)
Q = pd.DataFrame({"s": eq, "spy": C.SPY, "qqq": C.QQQ}); split = e2.index[0]
DD = Q / Q.cummax() - 1; n1 = len(e0) + len(e1); wk = (np.arange(len(Q)) - n1) // 5; last = Q.groupby(wk).tail(1); worst = DD.groupby(wk).min(); out = {"risk": RISK, "split": str(split.date()), "real_from": str(e1.index[0].date()), "end": str(Q.index[-1].date()), "curve": {"d": [str(d.date()) for d in last.index], **{k: last[k].round(4).tolist() for k in Q}, **{"dd_" + k: worst[k].round(4).tolist() for k in Q}}}
U = Q.iloc[n1 - 1:]; udd = (U / U.cummax() - 1).groupby(wk[n1 - 1:]).min(); out["curve"] |= {"udd_" + k: udd[k].round(4).tolist() for k in Q}   # drawdowns of the unseen years on their own, measured from the last design day
assert len(udd) == sum(d >= out["split"] for d in out["curve"]["d"]) + 1 and last.index[-len(udd)] == e1.index[-1]
def ols(r, X): m = sm.OLS(r, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10}); return {"alpha": f(252 * 100 * m.params["const"], 1), "t": f(m.tvalues["const"]), "beta_spy": f(m.params["SPY"]), "beta_qqq": f(m.params["QQQ"])}
TB = np.log1p(pd.read_parquet("data/treasury.parquet").assign(date=lambda d: pd.to_datetime(d["date"]) if "date" in d else pd.to_datetime(d.index)).set_index("date")["3_month"].astype(float) / 100).sort_index()
def block(eq, L, a, b):
    """Sharpe ratios are all measured above T-bills. The simulation pays no interest on idle cash, so its return already is an excess return."""
    c = C[a:b]; r = eq.pct_change().dropna(); rf = TB.reindex(TB.index.union(r.index)).ffill().reindex(r.index) / 252; o = {"from": str(eq.index[0].date()), "to": str(eq.index[-1].date()), "trades": len(L), "per_year": f(len(L) / (len(eq) / 252), 0), "win": f(100 * (L.r > 0).mean(), 1), "avg": f(100 * L.r.mean(), 1), "avg_win": f(100 * L.r[L.r > 0].mean(), 1), "avg_loss": f(100 * L.r[L.r <= 0].mean(), 1), **ols(r, c.pct_change().loc[r.index])}
    for k, v in (("s", eq), ("spy", c.SPY), ("qqq", c.QQQ)): z = stats(v); q = v.pct_change().dropna(); x = q - (0 if k == "s" else rf); o[k] = {"cagr": f(z["CAGR%"], 1), "vol": f(z["vol%"], 1), "sharpe": f(x.mean() / x.std() * 252 ** .5), "dd": f(z["maxDD%"], 1)}
    o["with_interest"] = f(100 * ((1 + r + rf).prod() ** (252 / len(r)) - 1), 1); o["tbill"] = f(100 * (np.exp(252 * rf.mean()) - 1), 1); return o
out["periods"] = {"rebuilt": block(e0, L0, e0.index[0], e0.index[-1]), "design": block(e1, L1, e1.index[0], e1.index[-1]), "unseen": block(e2, L2, e2.index[0], e2.index[-1]), "all": block(eq, pd.concat([L0, L1, L2]), eq.index[0], eq.index[-1])}
rows = []; prev = {"s": 1.0, "spy": 1.0, "qqq": 1.0}
for y, g in Q.groupby(Q.index.year): z = g.iloc[-1]; rows.append({"y": int(y), **{k: f(100 * (z[k] / prev[k] - 1), 1) for k in Q}, "kind": "unseen" if y >= split.year else "real" if y >= START.year else "rebuilt"}); prev = z
out["years"] = rows
S = {nm: {k: {"n": len(g), "avg": f(100 * g.r.mean(), 1), "win": f(100 * (g.r > 0).mean(), 0)} for k, g in L.groupby("state")} for nm, L in (("rebuilt", L0), ("design", L1), ("unseen", L2))}; out["states"] = [{"state": k, **{nm: S[nm].get(k) for nm in S}} for k in ("panic", "dip", "stale", "up")]; out["rebuilt"] = json.load(open("data/rebuilt.json"))
ed = np.array([-1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .5, .7, .9, 1.1, 1.5, 9]); out["hist"] = {"edges": ed.tolist(), "design": np.histogram(L1.r, ed)[0].tolist(), "unseen": np.histogram(L2.r, ed)[0].tolist()}
out["unseen_trades"] = [[str(t.entry.date()), str(t.exit.date()), t.sym, t.state, f(100 * t.r, 1), int(t.held)] for t in L2.sort_values("entry").itertuples()]
T = [[re.sub(r"[*]", "", c).strip() for c in l.strip().strip("|").split("|")] for l in open("reports/PROTOCOL.md").read().split("## Holdout result")[1].splitlines() if l.startswith("|")]; out["checks"] = {"head": T[0], "rows": T[2:]}
rb = pd.read_parquet("data/robust.parquet"); out["robust"] = [{"what": r.what, "value": r.value, "sharpe": f(r.Sharpe), "win": f(r["win%"], 0), "avg": f(r["avg r%"], 1)} for _, r in rb.iterrows()]; out["luck"] = {k: (f(v, 3) if isinstance(v, float) else v) for k, v in json.load(open("data/luck.json")).items()}
_, u1, _ = show({}, D0, Spec(risk=.01, cap_total=.12)); u1 = u1[START:]; x = np.concatenate([RB.unit.pct_change().fillna(0).to_numpy(), u1.pct_change().fillna(0).to_numpy(), e2.pct_change().fillna(0).to_numpy() * .01 / RISK]); risks = [.01, .02, .03, .04, .05, .06, .07, .08, .10, .12, .15, .20]; odds = {"risks": risks}
for lab, cut in (("full", 0.), ("half", .5), ("none", 1.)):
    P0 = bootstrap_paths(x - cut * x.mean(), 252, 20000, 15, 1); res = []
    for k in risks:
        W = np.cumprod(1 + np.maximum(P0 * k / .01, -.9), 1); dd = (W / np.maximum(np.maximum.accumulate(W, 1), 1) - 1).min(1); q = 100 * (W[:, -1] - 1); m = W[:, 20::21][:, :12]; m = np.column_stack([np.ones(len(W)), m])
        res.append({"p5": f(np.quantile(q, .05), 1), "p25": f(np.quantile(q, .25), 1), "p50": f(np.median(q), 1), "p75": f(np.quantile(q, .75), 1), "p95": f(np.quantile(q, .95), 1), "lose": f(100 * (q < 0).mean(), 1), "double": f(100 * (q >= 100).mean(), 1), "dd50": f(100 * (dd < -.5).mean(), 1), "dd_med": f(100 * np.median(dd), 1), "half": f(100 * (q < -50).mean(), 1), "fan": [[f(100 * (v - 1), 1) for v in np.quantile(m[:, j], (.05, .25, .5, .75, .95))] for j in range(13)]})
    odds[lab] = res
out["odds"] = odds
code = {"panic": 0, "dip": 1, "up": 2, "stale": 3, "down": 4}; lead = lambda px, d: pd.concat([classify(px[s], cb.vix, cb.vix3m, FRESH_MAX).state.map(code) for s in px], axis=1).min(axis=1).reindex(d).astype(int); st = pd.concat([lead({s: IX[IX.sym == s].set_index("date").close.sort_index() for s in ("SPX", "NDX")}, e0.index), lead({s: B[B.sym == s].set_index("date").close for s in ("SPY", "QQQ")}, u1.index)])
u = pd.concat([RB.unit.pct_change().fillna(0), u1.pct_change().fillna(0)]); w5 = np.arange(len(u)) // 5; g = ((1 + u).groupby(w5).prod() - 1).to_numpy(); s0 = st.shift(1).fillna(2).groupby(w5).first().astype(int).to_numpy(); out["goal"] = {}
for lab, cut in (("full", 0.), ("half", .5)): m = SizingMDP(g, s0, cut); pol, V, xg = m.goal(2.0); W = simulate_goal(m, pol, xg); out["goal"][lab] = {"double": f(100 * (W >= 1.99).mean(), 0), "below_half": f(100 * (W < .5).mean(), 0)}
json.dump(out, open("optedge/app/static/research.json", "w"), separators=(",", ":"), allow_nan=False); import os; print(os.path.getsize("optedge/app/static/research.json") // 1024, "KB")
print(json.dumps(out["periods"], indent=0)); print(pd.DataFrame(out["years"]).to_string(index=False)); print(out["states"]); print(out["goal"], out["luck"]); print(pd.DataFrame([{"risk": k, **{a: b for a, b in r.items() if a != "fan"}} for k, r in zip(risks, odds["full"])]).to_string(index=False)); print(pd.DataFrame([{"risk": k, **{a: b for a, b in r.items() if a != "fan"}} for k, r in zip(risks, odds["half"])]).to_string(index=False)); print(out["checks"]["rows"][0])
