"""The new version put together: calls early in the week (first two sessions, at most three sessions, never over a weekend), put spreads as before, and bond calls into the last close of the month.
Which mix of sizes? Coarse grid, whole account at equal risk. M = 2004-2010 (first year with bond volatility), R = 2011-2022."""
import time, itertools, sys; from bench import *; from joblib import Parallel, delayed; from s155_week_rule import week; from s147_bond_engine import bond_trades
ERA["M"] = (False, "2004-02-02", "2010-12-31")
BONDS = {"3 before": (3,), "4+3 before": (4, 3), "5+4+3 before": (5, 4, 3), "4 before": (4,), "2 before": (2,), "3+2 before": (3, 2)}
def rule(b, mult=1.5, spread=1.):
    i, left = week(b.D); n = len(b.D); return dict(call_on=lambda z, w: (z >= .5) & (i < 2) & (left >= 1), call=dict(hold=np.maximum(np.minimum(left, 3), 1)), call_units=np.full(n, mult), spread_units=np.full(n, spread))
def job(names, B1):
    b = Bench(); out = []
    for nm, m, s, e, sh in names:
        ex = []
        if sh: t, p = B1[e]; ex = [(t.assign(units=t.units * sh), p)]
        out.append(b.row(nm, lambda real: b.standard(real, extra=ex, **rule(b, m, s))) | dict(calls=m, spreads=s, bonds=sh, entry=e))
    return out
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); B1 = dict(zip(BONDS, Parallel(6)(delayed(lambda c: (lambda x: (x[0].drop(columns="side"), x[1]))(bond_trades(b, call=c, put=(), share=1.)))(c) for c in BONDS.values())))
    G = [("weekly rule, no bonds", 1.5, 1., "3 before", 0.)] + [(f"bonds {e}, 6%", 1.5, 1., e, .06) for e in BONDS] + [(f"calls x{m:g}, spreads x{s:g}, bonds {100 * sh:g}%", m, s, "3 before", sh) for m, s, sh in itertools.product((1., 1.5, 2.), (.5, 1., 1.5), (.03, .06, .09, .12))]
    parts = [G[k::14] for k in range(14)]; R = [r for p in Parallel(14)(delayed(job)(p, B1) for p in parts) for r in p]; D = pd.DataFrame(R).set_index("variant").loc[[g[0] for g in G]].reset_index(); show(D.drop(columns=["entry", "calls", "spreads", "bonds"])); D.to_pickle("data/s157.pkl"); print(f"{time.time() - t0:.0f}s")
