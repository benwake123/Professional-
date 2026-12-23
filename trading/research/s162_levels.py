"""Sizes for the three risk levels of version 3, next to those of version 2. Development years only."""
import time; from bench import *; from s147_bond_engine import bond_trades; from s157_combine import rule
from s161_candidate import make, year
ERA["M"] = (False, "2004-02-02", "2010-12-31")
if __name__ == "__main__":
    b = Bench(); B1 = bond_trades(b, call=(3,), put=(), share=1.); rows = []
    for nm, call, spread, cap, bond in (("careful", .006, .05, .25, .04), ("careful+", .0065, .05, .25, .04), ("standard a", .01125, .08, .4, .06), ("standard b", .0125, .08, .4, .08), ("standard c", .0135, .08, .4, .08), ("standard d", .015, .08, .4, .09), ("aggressive a", .01875, .1, .5, .1), ("aggressive b", .02, .1, .5, .12), ("aggressive c", .0225, .1, .5, .14), ("aggressive d", .025, .1, .5, .15)):
        o = {"level": nm, "calls": 100 * call, "spreads": 100 * spread, "bonds": 100 * bond}
        for era, (real, *_) in ERA.items(): T, P = make(b, real, True, mult=1., share=bond * .0075 / call, bonds=B1); e, X, U = b.account(T, P, era, 1., (call, spread), (.45, cap, .95)); s = stats(e, X); y = year(e); o |= {f"CAGR {era}": 100 * s["CAGR"], f"SR {era}": s["Sharpe"], f"vol {era}": 100 * e.pct_change().std() * 252 ** .5, f"fall {era}": 100 * s["maxdd"], f"worst day {era}": 100 * s["worst_day"], f"yrs>=100 {era}": f"{(y >= 100).sum()}/{len(y)}", f"lose {era}": int((y < 0).sum())}
        rows.append(o)
    show(rows)
