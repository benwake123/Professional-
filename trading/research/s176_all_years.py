"""After the test of version 3 failed: every building block again, on all years at once, including 2023-2026, which are no longer unseen. What holds in every period? Nothing found here is proven;
the proof can only come from live practice trading. Sharpe ratio of the whole account per period, sized so that 2011-2022 has 45% yearly volatility."""
import time, sys; from v3 import *; from real26 import Market; from joblib import Parallel, delayed
PER = {"98-10 model": ("dev", False, "1998-01-02", "2010-12-31"), "11-16": ("dev", True, "2011-01-03", "2016-12-30"), "17-22": ("dev", True, "2017-01-03", "2022-12-23"), "23-25": ("2023", True, "2023-01-03", "2025-12-23"), "26": ("2026", True, "2026-01-02", "2026-12-21")}
def worlds():
    W = {k: World(k) for k in ("dev", "2023", "2026")}; W["2026"].markets = {"TLT": Market("TLT", "2026-01-01", "2026-12-22", "after the test: all years together")}; return W
def build(w, real, o):
    """Trades of one variant. week: call days and holds of version 3; size: how calls are sized; bonds: (share of bond calls, of bond puts); spreads: when."""
    i, left = week(w.D); n = len(w.D); on = w.size > 1
    if w.D[-1].dayofweek < 4 and left[-1] == 0: left = left.copy(); k = w.D.isocalendar().week.to_numpy(); left = left + np.where((k == k[-1]) & (w.yr == w.yr[-1]), still(w.D[-1]), 0)
    u = {"score": np.ones(n), "one": np.ones(n), "gap2": np.where(on, 2., 1.), "gap3": np.where(on, 3., 1.), "only": np.where(on, 2., 0.), "gap2 score": np.where(on, 2., 1.)}[o.get("size", "score")]; st = {"score": (.67, .8), "gap2 score": "half"}.get(o.get("size", "score"), ()); kw = dict(call=dict(hold=np.maximum(np.minimum(left, 3), 1)), call_on=lambda z, d: (z >= o.get("cut", .5)) & (i < 2) & (left >= 1)) if o.get("week") else dict(call=dict(hold=o.get("hold", 5)), call_on=lambda z, d: z >= o.get("cut", .5))
    if "exits" in o: kw["call"]["exits"] = o["exits"]
    sp = {"below": lambda z, d: (z >= 0) & (z < .5), "never": lambda z, d: z > 9, "all": lambda z, d: z >= 0, "no call": lambda z, d: (z >= 0) & ((z < .5) | ~on), "calm": lambda z, d: (z >= 0) & (z < .5) & on, "wild": lambda z, d: (z >= 0) & (z < .5) & ~on}[o.get("spreads", "below")]; ex = []; a, b = o.get("bonds", (0, 0))
    if a or b: t, p = w.bonds(); k = np.where(t.right > 0, a, b) > 0; ex = [(t[k].assign(units=t.units[k] * np.where(t.right[k] > 0, a, b)).drop(columns=["right", "strike", "expiry", "iv"], errors="ignore"), p[k])]
    return w.standard(real, call_units=u * o.get("mult", 1.), steps=st, spread_on=sp, extra=ex, **kw)
def acct(w, T, P, a, z, lam, tail=12):
    i0, i1 = w.D.searchsorted(a), min(w.D.searchsorted(z, "right") + tail, len(w.D)); m = ((T.day0 >= i0) & (T.day0 < w.D.searchsorted(z, "right")) & (T.day1 < i1)).to_numpy(); t = T[m].copy(); t["day0"] -= i0; t["day1"] -= i0; return simulate(t.reset_index(drop=True), P[m], w.D[i0:i1], start=1e5, call_share=.0075 * lam, spread_share=.08 * lam, cap_premium=min(.45 * max(lam, 1), .8), cap_spread=min(.4 * max(lam, 1), .8), cap_total=.95, stretch=3.)
def line(nm, o, W):
    X = {k: build(W[w], real, o) for k, (w, real, *_x) in PER.items() if k != "17-22"}; X["17-22"] = X["11-16"]; lo, hi = .2, 5.
    for _ in range(9):
        lam = np.sqrt(lo * hi); e = acct(W["dev"], *X["11-16"], "2011-01-03", "2022-12-23", lam)[0]; lo, hi = (lam, hi) if e.pct_change().std() * 252 ** .5 < .45 else (lo, lam)
    r = {k: acct(W[w], *X[k], a, z, lam)[0].pct_change().fillna(0) for k, (w, real, a, z) in PER.items()}; sh = lambda x: x.mean() / x.std() * 252 ** .5; R = pd.concat([r[k] for k in ("11-16", "17-22", "23-25", "26")]); N = pd.concat([r["23-25"], r["26"]]); q = (1 + R).cumprod(); f = lambda x: 100 * ((1 + x).prod() ** (252 / len(x)) - 1)
    return {"variant": nm, **{k: sh(v) for k, v in r.items()}, "11-26": sh(R), "23-26": sh(N), "a year 11-26": f(R), "a year 23-26": f(N), "2026 %": 100 * ((1 + r["26"]).prod() - 1), "worst fall": 100 * (q / q.cummax() - 1).min(), "size": lam}
def job(names): W = worlds(); return [line(nm, o, W) for nm, o in names]
G = [("version 2", {}), ("version 3", dict(week=1, size="gap2", mult=2.5, bonds=(.1, .04)))]
G += [(f"v2 calls, size {s}", dict(size=s)) for s in ("one", "gap2", "gap3", "only", "gap2 score")] + [(f"v2 calls, size {s}, no spreads", dict(size=s, spreads="never")) for s in ("score", "one", "gap2", "only")] + [(f"week rule, size {s}", dict(week=1, size=s, mult=1.7)) for s in ("score", "one", "gap2", "only")]
G += [(f"v2 calls, size {s}, spreads {q}", dict(size=s, spreads=q)) for s in ("gap2", "only") for q in ("all", "no call", "calm", "wild")] + [(f"v2 calls, size {s}, bonds {100 * a:g}/{100 * b:g}%", dict(size=s, bonds=(a, b))) for s in ("gap2", "only") for a, b in ((.05, .02), (.10, .04), (.05, 0), (0, .04))]
G += [(f"only hungry, any score, spreads {q}", dict(size="only", cut=0., spreads=q)) for q in ("below", "never")] + [(f"only hungry, score {c}", dict(size="only", cut=c)) for c in (.33, .67)] + [(f"only hungry, {h} sessions", dict(size="only", hold=h)) for h in (3, 4, 7, 10)] + [(f"only hungry, exits {x}", dict(size="only", exits=x)) for x in ((1., .6), (1., .75), (.75, .6), (.5, .75))]
if __name__ == "__main__": t0 = time.time(); parts = [G[k::14] for k in range(14)]; R = {r["variant"]: r for p in Parallel(14)(delayed(job)(p) for p in parts) for r in p}; D = pd.DataFrame([R[g[0]] for g in G]); pd.set_option("display.width", 250); print(D.round({c: 2 for c in D.columns[1:8]} | {c: 0 for c in D.columns[8:12]} | {"size": 2}).to_string(index=False)); D.to_pickle("data/s176.pkl"); print(f"{time.time() - t0:.0f}s")
