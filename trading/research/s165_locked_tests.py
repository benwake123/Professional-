"""The locked tests of version 3 (reports/PROTOCOL.md). `dry` = 2019-2022 with exactly this code; `2023` = 2023-2025 on real SPY and QQQ quotes, TLT on model prices; `2026` = every option on its own real quotes.
Version 2 runs on the same data next to it. Each of the last two modes is meant to be run once; every run is logged."""
import sys, json, time; from v3 import *
PER = {"dry": ("dev", "2019-01-02", "2022-12-23"), "2023": ("2023", "2023-01-03", "2025-12-23"), "2026": ("2026", "2026-01-02", "2026-12-21")}


def table(b, a, z):
    rows, eq = [], {}
    for v in (2, 3):
        for lv in LV[v]:
            T, P = b.trades(v, True, lv); e, X, U = account(b, T, P, a, z, lv, v); s = stats(e, X); y = e.resample("YE").last(); y = 100 * (y / np.r_[e.iloc[0], y.to_numpy()[:-1]] - 1); eq[v, lv] = (e, X, U); k = {"calls": (X.kind == CALL) & (X.sym != "TLT"), "spreads": X.kind == SPREAD, "bonds": X.sym == "TLT"}
            rows.append({"v": v, "level": lv, "trades": len(X), "win%": 100 * s["win"], **{f"{n} {w}": (100 * (X.pnl[m] > 0).mean() if w == "win%" else 100 * X.ret[m].mean()) if m.any() else np.nan for n, m in k.items() for w in ("win%", "avg%")}, "CAGR": 100 * s["CAGR"], "Sharpe": s["Sharpe"], "vol": 100 * s["vol"], "worst fall": 100 * s["maxdd"], "worst day": 100 * s["worst_day"], **{str(q.year): r for q, r in y.items()}})
    return pd.DataFrame(rows).round(2), eq


def by_session(b, a, z):
    """Average result of a call by the session of the week it was bought on: the exits of version 3 for the first two, those of version 2 for all."""
    i, left = week(b.D); m = (b.D >= a) & (b.D <= z); n = len(b.D); rows = []
    for nm, k, h in (("version 3: at most 3 sessions, not over the weekend", (i < 2) & (left >= 1), np.maximum(np.minimum(left, 3), 1)), ("version 2 exits, 1st or 2nd session of the week", i < 2, 5), ("version 2 exits, 3rd session or later", i >= 2, 5)):
        for days, on in (("filter days", lambda z_: z_ >= .5), ("all days", lambda z_: z_ >= 0)):
            x = []
            for s in ("SPY", "QQQ"): T, P = b.engine(s, True, on(b.sc[s]) & k & m, 1., 99, **CALL0 | dict(hold=h)); x.append(P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy()) if len(T) else None
            x = np.concatenate(x); rows.append({"calls": nm, "on": days, "n": len(x), "avg%": 100 * x.mean(), "win%": 100 * (x > 0).mean()})
    return pd.DataFrame(rows).round(1)


def by_size(b, a, z):
    """Every call of version 3 with its size and result in percent of the premium."""
    T, P = b.trades(3, True, bond=False); m = ((T.kind == CALL) & (b.D[T.day0] >= a) & (b.D[T.day0] <= z)).to_numpy(); r = 100 * P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1][m] / T.cost.to_numpy()[m]; return pd.DataFrame({"date": b.D[T.day0[m]], "sym": T.sym[m].to_numpy(), "size": T.units[m].to_numpy(), "score": T.score[m].to_numpy(), "result": r})


def index(b, a, z):
    X = pd.read_parquet("data/bars.parquet"); X = X[X.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="adj"); X = X.combine_first(pd.DataFrame({s: pd.Series(b.B.T[s].P[:, 3], b.D) for s in X}) if X.index[-1] < pd.Timestamp(z) and False else X); return X.pct_change().reindex(b.D).fillna(pd.DataFrame({s: pd.Series(b.B.T[s].P[:, 3], b.D).pct_change() for s in X}))[a:z]


def beyond(e, I, rate):
    """What is left after the moves of SPY and QQQ, and what the same amount of index on borrowed money would have made."""
    r = e.pct_change().reindex(I.index).fillna(0); A = np.column_stack([np.ones(len(r)), I]); c, *_ = np.linalg.lstsq(A, r.to_numpy(), rcond=None); u = r.to_numpy() - A @ c; se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * u.var()); beta = c[1:].sum(); f = beta * I.mean(axis=1) - (beta - 1) * rate.reindex(I.index, method="ffill").fillna(.04) / 252; g = (1 + f).cumprod(); return {"moves with the index": beta, "alpha a year %": 25200 * c[0], "t": c[0] / se[0], "that much index, a year %": 100 * (g.iloc[-1] ** (252 / len(g)) - 1), "its Sharpe": f.mean() / f.std() * 252 ** .5, "its worst fall %": 100 * (g / g.cummax() - 1).min()}


if __name__ == "__main__":
    t0 = time.time(); mode = sys.argv[1]; which, a, z = PER[mode]; pd.set_option("display.width", 250)
    if mode != "dry":
        with open("reports/holdout_access.jsonl", "a") as f: f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": f"third version, frozen test {mode}"}) + "\n")
    if mode == "2026":
        from real26 import Market
        why = "third version, frozen test 2026"; Q = panel26("2026-12-22", why); Q.to_parquet(FILES["2026"][2])
    b = World(which)
    if mode == "2026": b.markets = {"TLT": Market("TLT", "2026-01-01", "2026-12-22", why)}
    A, eq = table(b, a, z); print(A.to_string(index=False)); I = index(b, a, z); h = lambda s: (lambda g, r: f"{s}: {100 * (g.iloc[-1] ** (252 / len(g)) - 1):+.1f}% a year, Sharpe {r.mean() / r.std() * 252 ** .5:.2f}, worst fall {100 * (g / g.cummax() - 1).min():.1f}%")((1 + I[s]).cumprod(), I[s]); print("holding", h("SPY"), "|", h("QQQ"))
    print("\nafter the moves of the index:"); from real26 import rates; print(pd.DataFrame({f"v{v} {lv}": beyond(eq[v, lv][0], I, rates()) for v, lv in eq}).T.round(2).to_string())
    print("\ncalls by session of the week:"); print(by_session(b, a, z).to_string(index=False))
    C = by_size(b, a, z); print("\ncalls of version 3 by size:"); print(C.groupby("size").result.agg(["size", "mean", "median", lambda x: 100 * (x > 0).mean()]).set_axis(["n", "avg%", "median%", "win%"], axis=1).round(1).to_string())
    t, p = b.bonds(); m = ((b.D[t.day0] >= a) & (b.D[t.day0] <= z)); r = p[np.arange(len(t)), (t.day1 - t.day0).to_numpy() - 1] / t.cost.to_numpy(); t = t.assign(bought=b.D[t.day0], sold=b.D[t.day1], result=100 * r)[m]
    for k, nm in ((1, "bond calls"), (-1, "bond puts")): q = t[t.right == k]; print(f"\n{nm}: {len(q)}, average {q.result.mean():+.1f}%, winners {100 * (q.result > 0).mean():.0f}%, by year {q.groupby(q.bought.dt.year).result.mean().round(1).to_dict()}"); print(" ".join(f"{d:%y-%m}:{x:+.0f}" for d, x in zip(q.bought, q.result)))
    pd.to_pickle({"eq": {k: v[0] for k, v in eq.items()}, "trades": {k: v[1] for k, v in eq.items()}, "table": A, "bonds": t, "calls": C, "sessions": by_session(b, a, z), "index": I, "dates": b.D}, f"data/final3_{mode}.pkl"); print(f"{time.time() - t0:.0f}s")
