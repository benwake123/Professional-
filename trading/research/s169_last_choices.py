"""Last choices for version 3, all in the whole account at equal risk, development years only, with calls sized by the rebalancing gap (s168).
1. Is the week rule for calls still worth it?  2. A deeper or shorter bond call?  3. TLT puts over the first five sessions after months in which stocks beat bonds until the 15th session (the reverse flow; source: a blog, so checked on yields since 1977 first)."""
import time, sys; from v3 import *; from s166_two_signals import closes, rebalancing; from s168_gap_size import rk; from s147_bond_engine import bond_trades; from joblib import Parallel, delayed
ERA["M"] = (False, "2004-02-02", "2010-12-31")
def gap(D):
    s, b_ = closes(); return rk(rebalancing(s, b_)[0]).reindex(D).fillna(.5).to_numpy()
def ahead(D, spy, bond, day=15):
    """At every last session of a month: did stocks beat bonds from the month-end before to trading day 15?"""
    e = np.flatnonzero(np.r_[D.month[1:] != D.month[:-1], False]); return {D[b]: (spy[a + day] / spy[a] > bond[a + day] / bond[a]) for a, b in zip(e[:-1], e[1:]) if a + day <= b}
def reversal():
    s, _ = closes(); from s144_bond_cycle import dur; Y = pd.read_parquet("data/r3_yields.parquet")[:"2022-12-31"]; rows = []
    for col, n in (("DGS10", 10), ("DGS30", 30)):
        y = Y[col].dropna(); r = (-dur(y.shift(), n) * y.diff() / 100 + y.shift() / 100 / 252).fillna(0); p = (1 + r).cumprod(); D = p.index.intersection(s.index); p, q = p[D].to_numpy(), s[D].to_numpy(); A = ahead(D, q, p); pos = D.get_indexer(list(A)); f = pd.DataFrame({"m": [100 * 100 * (p[min(i + 5, len(p) - 1)] / p[i] - 1) for i in pos], "ahead": list(A.values())}, index=list(A))
        for a, z in ((1977, 1989), (1990, 2001), (2002, 2010), (2011, 2022)):
            g = f[(f.index.year >= a) & (f.index.year <= z)]
            for v in (True, False): x = g.m[g.ahead == v]; rows.append({"yield": col, "years": f"{a}-{z}", "stocks ahead": v, "n": len(x), "next 5 sessions, bp": x.mean(), "t": x.mean() / x.std() * len(x) ** .5}) if len(x) > 5 else None
    print(pd.DataFrame(rows).round(1).to_string(index=False))
def job(names, G0):
    w = World("dev"); D = w.D; n = len(D); i, left = week(D); h3 = np.maximum(np.minimum(left, 3), 1); early = (i < 2) & (left >= 1); size = np.where(G0 >= .67, 2., 1.) * 2.5; base = w.bonds(); std0 = None; out = []
    X = pd.read_parquet("data/r3_assets.parquet"); X = X[X.date <= "2022-12-31"].pivot(index="date", columns="sym", values="adj_close")[["TLT", "SPY"]].dropna(); A = ahead(X.index, X.SPY.to_numpy(), X.TLT.to_numpy())
    c = lambda t, p, sh: sh * p[np.arange(len(t)), (t.day1 - t.day0).to_numpy() - 1] / t.cost.to_numpy()
    for nm, o in names:
        t, p = base if "bond" not in o else bonds_model(w, **o["bond"]); sh = .08 * c(*base, 1.).std() / c(t, p, 1.).std(); ex = [(t.assign(units=t.units * sh / .0075), p)] if o.get("share", 1) else []
        if "put" in o:
            q, u = bond_trades(w, call=(), put=(0,), share=0., put_share=1., leave=5, **o["put"]); k = np.array([A.get(D[j], False) for j in q.day0]) == o.get("when", True); q, u = q[k].drop(columns="side"), u[k]; s2 = o["risk"] * .08 * c(*base, 1.).std() / c(q, u, 1.).std(); ex.append((q.assign(units=q.units * s2), u)); r = c(q, u, 1.)
        else: r = c(t, p, 1.)
        ex = [(a.assign(units=a.units * (.0075 if a is ex[0][0] and not ("put" in o and len(ex) == 1) else 1)), b) for a, b in ex]
        y = D[(q if "put" in o else t).day0].year; kw = dict(call_on=lambda z, d: (z >= .5) & early, call=dict(hold=h3)) if o.get("week", True) else {}
        x = w.row(nm, lambda real: w.standard(real, call_units=size if o.get("gap", True) else np.full(n, 1.667), steps=() if o.get("gap", True) else (.67, .8), extra=ex, **kw)); out.append(x | {"trades": len(r), "avg%": 100 * r.mean(), "won%": 100 * (r > 0).mean(), "Sharpe alone": r.mean() / r.std() * (len(r) / 19) ** .5, "04-10": 100 * r[y <= 2010].mean(), "11-22": 100 * r[y > 2010].mean(), "share%": 100 * (s2 if "put" in o else sh)})
    return out
G = [("version 3 before the gap", dict(gap=False)), ("version 3 with the gap", {}), ("... with the call rule of version 2", dict(week=False)), ("version 2 calls, gap, no bonds", dict(week=False, share=0)), ("week rule, gap, no bonds", dict(share=0))]
G += [(f"bond call {int(100 * d)} delta, {w} days", dict(bond=dict(delta=d, want=w))) for d in (.35, .65, .75, .85) for w in (11, 16, 23)] + [("bond call 50 delta, 11 days", dict(bond=dict(want=11))), ("bond call 50 delta, 23 days", dict(bond=dict(want=23)))] + [(f"bond call 75 delta, 16 days, {b} before", dict(bond=dict(delta=.75, want=16, before=b))) for b in (4, 5)]
G += [(f"+ puts {int(100 * d)} delta, {w} days, risk {k:g}", dict(put=dict(delta=d, want=w), risk=k)) for d, w in ((.5, 16), (.7, 13)) for k in (.5, 1.)] + [("+ puts after the other months", dict(put=dict(delta=.7, want=13), risk=.5, when=False))]
if __name__ == "__main__":
    t0 = time.time(); reversal(); G0 = gap(World("dev").D); parts = [G[k::14] for k in range(14)]; R = {r["variant"]: r for p in Parallel(14)(delayed(job)(p, G0) for p in parts) for r in p}; show([R[g[0]] for g in G]); print(f"{time.time() - t0:.0f}s")
