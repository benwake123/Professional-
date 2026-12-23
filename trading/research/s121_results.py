"""Collects everything the dashboard shows about the tested strategy: optedge/app/static/research.json (track record, odds, stress tests) and optedge/app/replay.json (every year's trades for the time machine).
Four periods, each started anew with $100,000 and then chained: model quotes 1997-2010, real quotes 2011-2022 (design), 2023-2025 and 2026 (unseen). Version 2 is what trades; the challenger (s179) is shown next to it."""
import json, sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s119_final_tests import *
from s118_stress import scramble, shifted
ERA = (("model", "1997-01-02", "2010-12-31", False), ("design", "2011-01-03", "2022-12-23", True), ("unseen", "2023-01-03", "2025-12-23", True), ("y2026", "2026-01-02", "2026-12-21", True)); r2 = lambda x, n=2: None if x is None or not np.isfinite(x) else round(float(x), n)


def world():
    B = Book(until="2026-12-21"); D = B.dates; sc = {s: np.full(len(D), -1.) for s in ("SPY", "QQQ")}
    for f, a in (("data/score_final.pkl", "1990"), ("data/final_2023.pkl", "2023"), ("data/final_2026.pkl", "2026")):
        x = pd.read_pickle(f); q, d = x if isinstance(x, tuple) else (x["score"], x["dates"])
        for s in sc: v = pd.Series(q[s], d)[a:]; sc[s][D.get_indexer(v.index)] = v.to_numpy()
    R = {"model": None, "design": {**panels(dates=D)}} | {k: {q: v.drop_duplicates("date").set_index("date").reindex(D) for q, v in pd.read_parquet(f"data/real_{f}.parquet").groupby(["sym", "struct", "bucket"])} for k, f in (("unseen", "2023"), ("y2026", "2026"))}; return B, D, sc, R


def trades_of(B, sc, R, era, **k): nm, a, b, real = era; T, P = trades(B, sc, real, panel=R[nm], first=a, last=b, **k); m = (T.day1 < len(B.dates)).to_numpy(); return T[m].reset_index(drop=True), P[m]


def account(D, T, P, a, b, level, start=100_000., tail=0):
    i0, i1 = D.searchsorted(a), min(D.searchsorted(b, "right") + tail, len(D)); T = T.assign(day0=T.day0 - i0, day1=T.day1 - i0); m = (T.day0 < i1 - i0).to_numpy(); T, P = T[m].reset_index(drop=True), P[m]; late = T.day1 > i1 - i0 - 1; T.loc[late, "day1"] = i1 - i0; return simulate(T, P, D[i0:i1], start=start, **LEVELS[level], **COMMON)


def line(e, X=None, idx=None):
    r = e.pct_change().fillna(0); out = {"cagr": r2(100 * ((e.iloc[-1] / e.iloc[0]) ** (365.25 / max((e.index[-1] - e.index[0]).days, 1)) - 1), 1), "sharpe": r2(r.mean() / r.std() * np.sqrt(252)), "dd": r2(100 * (e / e.cummax() - 1).min(), 1), "day": r2(100 * r.min(), 1), "vol": r2(100 * r.std() * np.sqrt(252), 1)}
    if idx is not None:
        A = np.column_stack([np.ones(len(r)), idx.reindex(r.index).fillna(0)]); b, *_ = np.linalg.lstsq(A, r.to_numpy(), rcond=None); u = r.to_numpy() - A @ b; se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * u.var()); out |= {"alpha": r2(25200 * b[0], 1), "alpha_t": r2(b[0] / se[0], 1), "beta": r2(b[1:].sum())}
    if X is not None: c = X.kind == CALL; out |= {"trades": len(X), "win": r2(100 * (X.pnl > 0).mean(), 1), "win_calls": r2(100 * (X.pnl[c] > 0).mean(), 1), "win_spreads": r2(100 * (X.pnl[~c] > 0).mean(), 1)}
    return out


def by_kind(T, P):
    last = P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1]; out = {}; c = T.kind == CALL
    for k, m, u in (("calls", c, T.cost), ("spreads", ~c, T.credit)):
        m = m.to_numpy(); x = last[m] / u[m].to_numpy(); y = last[m] / T.cost[m].to_numpy(); w = x > 0; h = (T.day1 - T.day0)[m]; out[k] = {"n": int(m.sum()), "win": r2(100 * w.mean(), 1), "avg": r2(100 * x.mean(), 1), "avg_risk": r2(100 * y.mean()), "avg_win": r2(100 * x[w].mean(), 0), "avg_loss": r2(100 * x[~w].mean(), 0), "held": r2(h.mean(), 1), "cost": r2(T.cost[m].median(), 0), "hist": np.histogram(np.clip(x, -1.05, 2.95) if k == "calls" else np.clip(x, -5.9, 1.05), bins=np.arange(-1.1, 3.01, .1) if k == "calls" else np.arange(-6., 1.11, .25))[0].tolist()}
    return out


def odds(r, seeds=20_000, block=20, days=252):
    """One-year outcomes from reshuffled blocks of daily returns; `keep` = share of the average daily gain that continues."""
    rng = np.random.default_rng(0); out = {}
    for nm, keep in (("full", 1.), ("half", .5), ("none", 0.)):
        x = np.log1p(r - (1 - keep) * r.mean()); i = (rng.integers(0, len(x) - block, (seeds, days // block + 1))[:, :, None] + np.arange(block)).reshape(seeds, -1)[:, :days]; c = np.cumsum(x[i], 1); e = np.exp(c); end = e[:, -1] - 1; dd = (e / np.maximum.accumulate(np.maximum(e, 1.), 1) - 1).min(1); q = [0, *range(20, days, 21), days - 1]
        out[nm] = {"p5": r2(100 * np.quantile(end, .05), 0), "p25": r2(100 * np.quantile(end, .25), 0), "p50": r2(100 * np.median(end), 0), "p75": r2(100 * np.quantile(end, .75), 0), "p95": r2(100 * np.quantile(end, .95), 0), "double": r2(100 * (end >= 1).mean(), 1), "lose": r2(100 * (end < 0).mean(), 0), "dd30": r2(100 * (dd <= -.3).mean(), 0), "dd50": r2(100 * (dd <= -.5).mean(), 1), "fan": [[0] * 5] + [[r2(100 * v, 1) for v in np.quantile(e[:, j] - 1, (.05, .25, .5, .75, .95))] for j in q[1:]]}
    return out


def gap(B, D, sc, TT, res):
    """How much do model prices flatter the strategy? The same days traded on both kinds of prices, in the years that have real quotes."""
    avg = lambda T, P: r2(100 * (P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy())[(T.kind == CALL).to_numpy()].mean(), 1); out = []
    for k, a, b, _ in ERA[1:]: M = trades_of(B, sc, {k: None}, (k, a, b, False)); e = account(D, *M, a, b, "standard")[0]; one = k == "y2026"; out.append({"period": k, "real": res["years"][-1]["standard"] if one else res["periods"][k]["standard"]["cagr"], "model": r2(100 * (e.iloc[-1] / 1e5 - 1), 1) if one else line(e)["cagr"], "calls_real": avg(*TT[k]), "calls_model": avg(*M)})
    return out


def rival():
    """Version 2 and the challenger side by side since 2004, every period from $100,000. All of these years were known when the challenger was put together."""
    import s179_challenger as ch
    W = ch.worlds(); out = {"levels": {k: dict(zip(("call", "spread", "cap", "bondcall", "bondput"), v)) for k, v in ch.LV4.items()}, "periods": {}, "years": {}}
    for lv in ch.LV4:
        for v, nm in ((2, "v2"), (4, "v4")):
            for k, (w, real, a, z) in ch.SPAN.items():
                e, X, _ = ch.both(W[w], real, lv, v, a, z); s = ch.stats(e, X); end = e[:z]; out["periods"].setdefault(lv, {}).setdefault(nm, {})[k] = {"cagr": r2(100 * (end.iloc[-1] / 1e5 - 1) if k == "y2026" else 100 * s["CAGR"], 1), "sharpe": r2(s["Sharpe"]), "dd": r2(100 * s["maxdd"], 1)}
                if lv == "standard": q = end.resample("YE").last(); [out["years"].setdefault(d.year, {}).update({nm: r2(100 * (x / p - 1), 1)}) for d, x, p in zip(q.index, q, np.r_[1e5, q.to_numpy()[:-1]])]
    out["years"] = [{"y": y, **v} for y, v in sorted(out["years"].items())]; return out


if __name__ == "__main__":
    t0 = time.time(); B, D, sc, R = world(); X = pd.read_parquet("data/bars.parquet"); X = X[X.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="adj").reindex(D); px = {s: pd.Series(B.T[s].P[:, 3], D) for s in ("SPY", "QQQ")}; idx = pd.DataFrame({s: X[s].pct_change().fillna(px[s].pct_change()) for s in ("SPY", "QQQ")}).fillna(0)
    TT = {e[0]: trades_of(B, sc, R, e) for e in ERA}; res = {"levels": {k: {"call": v["call_share"], "spread": v["spread_share"], "cap": v["cap_spread"]} for k, v in LEVELS.items()}, "eras": [{"key": k, "from": a, "to": b, "real": real} for k, a, b, real in ERA], "periods": {}, "years": []}; ret = {}
    for lv in LEVELS:
        parts = []
        for (nm, a, b, _) in ERA: e, Y, U = account(D, *TT[nm], a, b, lv); parts.append(e.pct_change().fillna(e.iloc[0] / 100_000. - 1)); res["periods"].setdefault(nm, {})[lv] = line(e, Y, idx) | {"used": r2(100 * U.use.mean(), 0), "used_max": r2(100 * U.use.max(), 0), "open": r2(U.open.mean(), 1)}
        ret[lv] = pd.concat(parts); ret[lv] = ret[lv][~ret[lv].index.duplicated()]
    for nm, a, b, _ in ERA:
        for s in ("SPY", "QQQ"): res["periods"][nm][s] = line((1 + idx[s][a:b]).cumprod())
        res["periods"][nm]["kinds"] = by_kind(*TT[nm])
    EQ = {nm: pd.read_pickle(f"data/final3_{f}.pkl")["eq"] for nm, f in (("unseen", "2023"), ("y2026", "2026"))}        # the locked tests were run once; show exactly what they gave (they let the last trades finish, the accounts above close them on the last day)
    for nm, eq in EQ.items():
        H = hold(*next(x[1:3] for x in ERA if x[0] == nm))
        for lv in LEVELS: q = stats(eq[2, lv]); res["periods"][nm][lv] |= {"cagr": r2(100 * q["CAGR"], 1), "sharpe": r2(q["Sharpe"]), "dd": r2(100 * q["maxdd"], 1), "day": r2(100 * q["worst_day"], 1)}
        for s in H.index: res["periods"][nm][s] |= {"cagr": r2(H.CAGR[s], 1), "sharpe": r2(H.Sharpe[s]), "dd": r2(H["worst fall"][s], 1)}
    N = res["periods"]["both"] = {}; rate = lambda r: r2(100 * ((1 + r).prod() ** (252 / len(r)) - 1), 1); fall = lambda r: r2(100 * ((q := (1 + r).cumprod()) / np.maximum(q.cummax(), 1.) - 1).min(), 1); sh = lambda r: r2(r.mean() / r.std() * 252 ** .5)      # everything the system had never seen, in a row
    for lv in LEVELS:
        r = pd.concat([EQ[k][2, lv].pct_change().fillna(0) for k in EQ]); a, b = (res["periods"][k][lv] for k in EQ); kinds = {k: [res["periods"][e]["kinds"][k] for e in EQ] for k in ("calls", "spreads")}; w = lambda q: r2(sum(x["win"] * x["n"] for x in q) / sum(x["n"] for x in q), 1); one = r.groupby(r.index).first(); A = np.column_stack([np.ones(len(one)), idx.reindex(one.index).fillna(0)]); beta = np.linalg.lstsq(A, one.to_numpy(), rcond=None)[0]; u = one.to_numpy() - A @ beta
        N[lv] = {"cagr": rate(r), "sharpe": sh(r), "dd": fall(r), "day": r2(100 * r.min(), 1), "trades": a["trades"] + b["trades"], "win": r2((a["win"] * a["trades"] + b["win"] * b["trades"]) / (a["trades"] + b["trades"]), 1), "win_calls": w(kinds["calls"]), "win_spreads": w(kinds["spreads"]), "times": r2((1 + r).prod()), "alpha": r2(25200 * beta[0], 1), "alpha_t": r2(beta[0] / np.sqrt(np.linalg.inv(A.T @ A)[0, 0] * u.var()), 1), "beta": r2(beta[1:].sum())}
    for s in ("SPY", "QQQ"): r = idx[s]["2023-01-03":"2026-12-21"]; N[s] = {"cagr": rate(r), "sharpe": sh(r), "dd": fall(r), "day": r2(100 * r.min(), 1)}
    real = ("design", "unseen", "y2026"); both = [pd.concat([TT[k][0] for k in real], ignore_index=True), np.vstack([TT[k][1] for k in real])]; res["kinds"] = by_kind(*both); days = ret["standard"].index; I = idx.reindex(days)
    for y in range(1997, 2027): k = days.year == y; res["years"].append({"y": y, "real": y >= 2011, **{lv: r2(100 * ((1 + ret[lv][k]).prod() - 1), 1) for lv in LEVELS}, **{s: r2(100 * ((1 + I[s][k]).prod() - 1), 1) for s in I}})
    cum = {**{lv: (1 + ret[lv]).cumprod() for lv in LEVELS}, **{s: (1 + I[s]).cumprod() for s in I}}

    def falls(c):
        """Distance below the last peak, counted anew in every period."""
        out = []
        for _, a, b, _ in ERA: x = c[a:b]; before = c[: x.index[0]].iloc[:-1]; out.append(x / np.maximum(x.cummax(), before.iloc[-1] if len(before) else 1.) - 1)
        return pd.concat(out)
    dd = {k: falls(c) for k, c in cum.items()}; w = np.unique(np.r_[np.arange(0, len(days), 5), len(days) - 1, [days.searchsorted(v[a:b].idxmin()) for v in dd.values() for _, a, b, _ in ERA], [days.searchsorted(x) for _, a, _, _ in ERA for x in (a,)]])      # one day a week, plus the worst day of each line
    res["curve"] = {"d": [d.strftime("%Y-%m-%d") for d in days[w]], **{k: [float(f"{v:.5g}") for v in c.iloc[w]] for k, c in cum.items()}, **{"dd_" + k: [r2(100 * v, 1) for v in v.iloc[w]] for k, v in dd.items()}}; print(f"accounts {time.time() - t0:.0f}s")
    # what the filter adds: the same trades on other days
    rows = []
    for nm in ("design", "unseen", "y2026"):
        e = next(x for x in ERA if x[0] == nm); T, P = trades(B, {s: np.where(v >= 0, .99, -1) for s, v in sc.items()}, True, panel=R[nm], first=e[1], last=e[2], cap=99); last = P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy(); real = np.array([sc[s][i] for s, i in zip(T.sym, T.day0)]); g = pd.cut(real, [0, .25, .5, .67, .8, 1.01], right=False); rows.append({"period": nm, "all": r2(100 * last.mean(), 1), "bands": [{"from": float(k.left), "to": min(float(k.right), 1.), "avg": r2(100 * v.mean(), 1), "win": r2(100 * (v > 0).mean(), 0), "n": len(v)} for k, v in pd.Series(last).groupby(g, observed=True)]})
    res["filter"] = rows
    # account sizes
    res["sizes"] = [{"start": s, **{nm: {k: v for k, v in (line(*account(D, *TT[nm], a, b, "standard", s)[:2]) | {"open": r2(account(D, *TT[nm], a, b, "standard", s)[2].open.iloc[:252].mean(), 1)}).items() if k in ("cagr", "dd", "trades", "open")} for nm, a, b, _ in ERA[1:3]}} for s in (5_000., 10_000., 25_000., 100_000., 1_000_000.)]; print(f"filter and sizes {time.time() - t0:.0f}s")
    res["odds"] = {lv: odds(ret[lv].to_numpy()) for lv in LEVELS}; res["odds_days"] = len(days)
    # stress tests and luck, on the design years and the model years
    S0 = {s: np.where(D <= "2022-12-31", v, -1.) for s, v in sc.items()}; E2 = [ERA[1], ERA[0]]
    def two(sc=S0, k={}, lv="standard", R=R): out = {}; [out.update({nm: line(*account(D, *trades_of(B, sc, R, e, **k), e[1], e[2], lv)[:1])}) for e in E2 for nm in (e[0],)]; return {n: {q: v[q] for q in ("cagr", "sharpe", "dd")} for n, v in out.items()}
    half = {}
    for k, q in R["design"].items():
        if k[1:] in (("call_20", "w3"), ("ps_10_3", "w1")): h = (q.mid0 + q.entry).abs(); q = q.copy(); q["maxloss"] += h; q["entry"] -= h; q[PNL] = q[PNL].sub(2 * h, axis=0); half[k] = q
    tests = [("As traded", {}), ("One day late", dict(sc=shifted(S0, 1))), ("Two days late", dict(sc=shifted(S0, 2))), ("Double the bid-ask spread", dict(k=dict(cost_mult=2.), R={**R, "design": half})), ("Calls from 0.40", dict(k=dict(cut=.4))), ("Calls from 0.60", dict(k=dict(cut=.6))), ("Calls 15-delta", dict(k=dict(call=(15, 21, "w3")))), ("Calls 30-delta", dict(k=dict(call=(30, 21, "w3")))), ("Calls two weeks out", dict(k=dict(call=(20, 14, "w2")))), ("Target 25%", dict(k=dict(call_exit=(.25, .6, 5, 1)))), ("Target 100%", dict(k=dict(call_exit=(1., .6, 5, 1)))), ("Stop 35%", dict(k=dict(call_exit=(.5, .35, 5, 1)))), ("No stop on calls", dict(k=dict(call_exit=(.5, INF, 5, 1)))), ("Hold winners 3 days", dict(k=dict(call_exit=(.5, .6, 5, 3)))), ("Out after 8 days", dict(k=dict(call_exit=(.5, .6, 8, 1))))]
    got = [two(**k) for _, k in tests]; res["stress"] = [{"name": n, **g} for (n, _), g in zip(tests, got)]; print(f"stress {time.time() - t0:.0f}s"); L = pd.read_parquet("data/luck_v2.parquet"); res["luck"] = {n: {"runs": len(L), "median": r2(L["CAGR " + c].median(), 0), "best": r2(L["CAGR " + c].max(), 0), "hist": np.histogram(L["SR " + c], bins=np.arange(-.5, 1.61, .1))[0].tolist(), "sharpe": res["stress"][0][n]["sharpe"], "cagr": res["stress"][0][n]["cagr"], "as_good": int((L["SR " + c] >= res["stress"][0][n]["sharpe"]).sum())} for n, c in (("design", "R"), ("model", "M"))}
    res["gap"] = gap(B, D, sc, TT, res); print(res["gap"]); res["rival"] = rival(); print(pd.DataFrame(res["rival"]["years"]).to_string(index=False)); print(json.dumps(res["rival"]["periods"]["standard"])); print(json.dumps(res["periods"]["both"])); print(f"rival {time.time() - t0:.0f}s")
    U = []
    for nm in ("unseen", "y2026"):
        e = next(x for x in ERA if x[0] == nm); _, Y, _ = account(D, *TT[nm], e[1], e[2], "standard"); i0 = D.searchsorted(e[1]); U += [[D[i0 + a].strftime("%Y-%m-%d"), D[min(i0 + b, len(D) - 1)].strftime("%Y-%m-%d"), s, int(k), r2(x), int(n), r2(100 * p / q, 1)] for a, b, s, k, x, n, p, q in zip(Y.day0, Y.day1, Y.sym, Y.kind, Y.score, Y.contracts, Y.pnl / (100 * Y.contracts), Y.cost / 100)]
    res["unseen_trades"] = U; out = "optedge/app/static/research.json"; json.dump(res, open(out, "w"), separators=(",", ":"), allow_nan=False); print(out, len(json.dumps(res)) // 1000, "kB")
    # time machine: each year on its own, from $100,000
    rp = {}
    for y in range(1998, 2027):
        nm, a, b, real = next(e for e in ERA if e[1][:4] <= str(y) <= e[2][:4]); T, P = TT[nm]; k = (T.date.dt.year == y).to_numpy(); q = D[D.year == y]; e, Y, _ = account(D, T[k].reset_index(drop=True), P[k], q[0], q[-1], "standard"); Pk = P[k][Y.index]; unit = np.where(Y.kind == CALL, Y.cost, Y.credit); rp[y] = {"real": real, "score": [[r2(max(v, 0), 3) for v in sc[z][D.year == y]] for z in ("SPY", "QQQ")], "equity": [int(round(v)) for v in e], "trades": [[int(a), int(b), int(s == "QQQ"), int(kd), int(n), int(round(p)), [r2(v, 2) for v in np.clip(path[: b - a] / u, -9, 9)]] for a, b, s, kd, n, p, path, u in zip(Y.day0, Y.day1, Y.sym, Y.kind, Y.contracts, Y.pnl, Pk, unit)]}
    json.dump(rp, open("optedge/app/replay.json", "w"), separators=(",", ":"), allow_nan=False); print("replay.json", len(json.dumps(rp)) // 1000, f"kB, {time.time() - t0:.0f}s"); pd.set_option("display.width", 230)
    for nm in TT: print(nm, pd.DataFrame({k: v for k, v in res["periods"][nm].items() if k != "kinds"}).T.to_string(), "\n", res["periods"][nm]["kinds"]["calls"] | {"hist": 0}, res["periods"][nm]["kinds"]["spreads"] | {"hist": 0})
    print(pd.DataFrame(res["years"]).to_string(index=False)); print(res["filter"]); print(json.dumps(res["sizes"])); print({k: {q: x for q, x in v["full"].items() if q != "fan"} for k, v in res["odds"].items()}); print({k: {q: x for q, x in v["half"].items() if q != "fan"} for k, v in res["odds"].items()}); print(pd.DataFrame([{"t": x["name"], **{f"{a} {b}": x[a][b] for a in ("design", "model") for b in ("cagr", "sharpe", "dd")}} for x in res["stress"]]).to_string(index=False)); print({k: {q: x for q, x in v.items() if q != "hist"} for k, v in res["luck"].items()}); print({y: (v["real"], len(v["trades"]), v["equity"][-1]) for y, v in rp.items()})
