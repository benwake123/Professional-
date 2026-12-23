"""How solid is the rebalancing gap as the size of a call? Neighbouring cut-offs, factors, windows and definitions; the same with dip measures instead (placebo); year by year and by reshuffling. Development years only.
Also the version the live program could use: SPY and IEF or TLT with dividends instead of the S&P 500 and the published 10-year yield."""
import time, sys; from v3 import *; from s166_two_signals import closes, rebalancing; from joblib import Parallel, delayed
ERA["M"] = (False, "1998-01-02", "2010-12-31")
def rk(x, n=750): return x.rolling(n, min_periods=250).rank(pct=True)
def signals():
    s, b_ = closes(); th, mom = rebalancing(s, b_); r = s.pct_change(); X = pd.read_parquet("data/bars.parquet"); X = X[X.date <= "2022-12-31"]; c = X[X.sym.isin(["SPY", "IEF", "TLT"])].pivot(index="date", columns="sym", values="adj"); out = {"gap": th}
    for q in ("IEF", "TLT"):
        k = c[["SPY", q]].dropna(); out[f"gap {q}"] = rebalancing(k.SPY, k[q].pct_change().fillna(0))[0].reindex(th.index).fillna(th)
    out["gap to 1.5 points"] = rebalancing(s, b_, np.arange(0, .0151, .001))[0]; out["gap 1 to 2.5 points"] = rebalancing(s, b_, np.arange(.01, .0251, .001))[0]
    out["dip 5 days"] = -np.log(s / s.shift(5)); out["dip 10 days"] = -np.log(s / s.shift(10)); out["below 20-day high"] = -s / s.rolling(20).max(); out["stocks minus bonds 10 days"] = -(np.log(s / s.shift(10)) - b_.rolling(10).sum()); out["dip 10 days per volatility"] = -np.log(s / s.shift(10)) / r.rolling(20).std(); return out
def job(names, S):
    w = World("dev"); D = w.D; n = len(D); i, left = week(D); h3 = np.maximum(np.minimum(left, 3), 1); t, p = w.bonds(); ex = [(t.assign(units=t.units * .08 / (.0125 / .0075)), p)]; early = (i < 2) & (left >= 1); out = []
    for nm, sig, win, cut, up, low, steps in names:
        g = rk(S[sig], win).reindex(D).fillna(.5).to_numpy() if win else (S[sig].reindex(D).to_numpy() > 0) * 1.; u = np.where(g >= cut, up, np.where(g < low, .5, 1.)); T = {}
        def make(real): T[real] = w.standard(real, call_on=lambda z, d: (z >= .5) & early, call=dict(hold=h3), call_units=1.667 * u, steps=steps, extra=ex); return T[real]
        r = w.row(nm, make); k = {}
        for era, (real, *_x) in ERA.items(): e, lam = w.equal_risk(*T[real], era); k[era] = e
        out.append((r, k))
    return out
G = [("version 3", "gap", 750, 2, 1, 0, (.67, .8)), ("one size for every score", "gap", 750, 2, 1, 0, ()), ("score steps 1, 1.5, 2", "gap", 750, 2, 1, 0, "half")]
G += [(f"gap {c:.0%}+ x{f:g}, one size for scores", "gap", 750, c, f, 0, ()) for c in (.5, .6, .67, .75) for f in (1.5, 2, 3)] + [(f"gap 67%+ x{f:g}, score steps 1, 1.5, 2", "gap", 750, .67, f, 0, "half") for f in (1.5, 2)] + [("gap 67%+ x1.5, score steps 1, 2, 3", "gap", 750, .67, 1.5, 0, (.67, .8)), ("gap 67%+ x2, lowest third half size", "gap", 750, .67, 2, .33, ())]
G += [(f"gap 67%+ x2, window {w}", "gap", w, .67, 2, 0, ()) for w in (500, 1000, 1500)] + [("gap below zero x2", "gap", 0, .5, 2, 0, ())] + [(f"{s} 67%+ x2", s, 750, .67, 2, 0, ()) for s in ("gap IEF", "gap TLT", "gap to 1.5 points", "gap 1 to 2.5 points", "dip 5 days", "dip 10 days", "below 20-day high", "stocks minus bonds 10 days", "dip 10 days per volatility")]
if __name__ == "__main__":
    t0 = time.time(); S = signals(); print(pd.DataFrame(S)["1998":].corr().loc["gap"].round(2).to_dict()); parts = [G[k::14] for k in range(14)]; R = {r[0]["variant"]: r for p in Parallel(14)(delayed(job)(p, S) for p in parts) for r in p}
    show([R[g[0]][0] for g in G]); rng = np.random.default_rng(0); sr = lambda x: x.mean(-1) / x.std(-1) * 252 ** .5
    for a, b in (("version 3", "gap 67%+ x2, one size for scores"), ("one size for every score", "gap 67%+ x2, one size for scores"), ("version 3", "one size for every score")):
        for era in ERA: x = pd.concat([R[v][1][era].pct_change().fillna(0) for v in (a, b)], axis=1).to_numpy(); n = len(x); i = (rng.integers(0, n - 20, (4000, n // 20 + 1))[:, :, None] + np.arange(20)).reshape(4000, -1)[:, :n]; d = sr(x[i, 1]) - sr(x[i, 0]); print(f"{era}: {b} against {a}: Sharpe {d.mean():+.2f}, 90% range {np.quantile(d, .05):+.2f} to {np.quantile(d, .95):+.2f}, better in {100 * (d > 0).mean():.0f}% of reshuffles")
    y = lambda e: (lambda q: pd.Series(100 * (q.to_numpy() / np.r_[e.iloc[0], q.to_numpy()[:-1]] - 1), q.index.year))(e.resample("YE").last()); print("\nyear by year at equal risk"); print(pd.DataFrame({v: pd.concat([y(R[v][1][era]) for era in ERA]) for v in ("version 3", "one size for every score", "gap 67%+ x2, one size for scores")}).T.round(0).astype(int).to_string()); print(f"{time.time() - t0:.0f}s")
