"""The locked tests of the second strategy. `dry` reruns 2019-2022 with exactly this code (must match development), `2023` opens 2023-2025 (real quotes), `2026` opens 2026 (model quotes; real SPY quotes as a cross-check in s120)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s116_account import *
from optedge import config
LEVELS = {"careful": dict(call_share=.004, spread_share=.05, cap_spread=.25), "standard": dict(call_share=.0075, spread_share=.08, cap_spread=.4), "aggressive": dict(call_share=.0125, spread_share=.1, cap_spread=.5)}
NEED = {"call_20": CALL_LEG(20), "ps_10_3": SPREAD_LEGS(10, 3)}; COMMON = dict(cap_premium=.45, cap_total=.95, stretch=3.)


def expiry_cost(T, P, B, dollars=3.):
    """Closing a spread by hand on expiry day instead of letting it settle costs about a cent per leg."""
    Q = P.copy(); m = (T.kind == SPREAD).to_numpy(); h = (T.day1 - T.day0).to_numpy() - 1; Q[np.flatnonzero(m), h[m]] -= dollars; return Q


def report(B, T, P, a, b, tail=12, start=100_000.):
    D = B.dates; i0, i1 = D.searchsorted(a), min(D.searchsorted(b, "right") + tail, len(D)); T = T[T.day1 < len(D)].copy() if False else T.copy(); T["day0"] -= i0; T["day1"] -= i0; rows, eq = [], {}
    for nm, k in LEVELS.items():
        e, X, U = simulate(T, P, D[i0:i1], start=start, **k, **COMMON); s = stats(e, X); y = e.resample("YE").last(); y = 100 * (y / np.r_[start, y.to_numpy()[:-1]] - 1); eq[nm] = (e, X, U); c = X[X.kind == CALL]; q = X[X.kind == SPREAD]
        rows.append({"level": nm, "trades": len(X), "win%": 100 * s["win"], "calls win%": 100 * (c.pnl > 0).mean(), "calls avg%": 100 * c.ret.mean(), "spreads win%": 100 * (q.pnl > 0).mean(), "spreads avg%": 100 * q.ret.mean(), "CAGR": 100 * s["CAGR"], "Sharpe": s["Sharpe"], "worst fall": 100 * s["maxdd"], "worst day": 100 * s["worst_day"], **{str(k.year): v for k, v in y.items()}})
    return pd.DataFrame(rows).round(2), eq


def hold(a, b):
    X = pd.read_parquet("data/bars.parquet"); X = X[X.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="adj")[a:b]; r = X.pct_change().dropna(); return pd.DataFrame({"CAGR": 100 * ((X.iloc[-1] / X.iloc[0]) ** (252 / len(r)) - 1), "Sharpe": r.mean() / r.std() * np.sqrt(252), "worst fall": 100 * (X / X.cummax() - 1).min()}).round(2)


if __name__ == "__main__":
    mode = sys.argv[1]; pd.set_option("display.width", 240); a, b, until, real = {"dry": ("2019-01-02", "2022-12-23", "2022-12-31", True), "2023": ("2023-01-03", "2025-12-23", "2025-12-31", True), "2026": ("2026-01-02", "2026-12-21", "2026-12-21", False)}[mode]; B = Book(until=until); D = score_all(until); sc = scores(D, "s", B.dates)
    if mode == "dry": old, d = pd.read_pickle("data/score_final.pkl"); print("scores equal to development:", {s: float(np.nanmax(np.abs(old[s] - sc[s]))) for s in old})
    if real: P0 = real_shapes(NEED, f"data/real_{mode}.parquet", ("SPY", "QQQ"), ("w1", "w3"), until=until, since={"dry": "2018-12-20", "2023": "2022-12-20"}[mode], unlock=f"second strategy, frozen test {mode}" if mode != "dry" else None); R = {k: q.drop_duplicates("date").set_index("date").reindex(B.dates) for k, q in P0.groupby(["sym", "struct", "bucket"])}
    else: config.HOLDOUT_LOG.open("a").write('{"ts": "%s", "reason": "second strategy, 2026 opened"}\n' % pd.Timestamp.now()); R = None
    T, P = trades(B, sc, real, panel=R, first=a, last=b); T, P = T[T.day1 < len(B.dates)].reset_index(drop=True), P[(T.day1 < len(B.dates)).to_numpy()]; A, eq = report(B, T, P, a, b); print(A.to_string(index=False)); print("same, paying $3 per contract to close spreads by hand at expiry:"); print(report(B, T, expiry_cost(T, P, B), a, b)[0].iloc[:, :12].to_string(index=False)); print("one day late:"); T1, P1 = trades(B, {s: np.r_[-1., v[:-1]] for s, v in sc.items()}, real, panel=R, first=a, last=b); k = (T1.day1 < len(B.dates)).to_numpy(); print(report(B, T1[k].reset_index(drop=True), P1[k], a, b)[0].iloc[:, :12].to_string(index=False)); print("holding the index:"); print(hold(a, b).to_string())
    c = T[T.kind == CALL]; q = pd.cut(c.score, [.5, .67, .8, 1.01], right=False); last = pd.Series(P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy()); print("calls by score band, average % and count:", {str(k): (round(100 * v.mean(), 1), len(v)) for k, v in last[c.index].groupby(q)}); pd.to_pickle({"eq": {k: v[0] for k, v in eq.items()}, "trades": {k: v[1] for k, v in eq.items()}, "score": sc, "dates": B.dates}, f"data/final_{mode}.pkl")
