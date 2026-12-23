"""Position sizing on top of the weekday rule (calls entered Monday or Tuesday, spreads on low-score days). Whole account at equal risk. Each rule uses only what is known at the close."""
import time; from bench import *
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); d = np.minimum(b.dow, 4); D = b.D; vix = b.B.cb.vix.reindex(D).ffill(); spx = b.B.ohlc["SPX"].close.reindex(D); ndx = b.B.ohlc["NDX"].close.reindex(D); r = np.log(spx).diff()
    rv = lambda n: np.sqrt(252 * (r ** 2).rolling(n).mean()) * 100; med = vix.rolling(252, min_periods=100).median(); one = np.ones(len(D)); f = lambda x: np.nan_to_num(np.asarray(x, float), nan=1.); up = (spx > spx.rolling(200).mean()).to_numpy(); q = vix.rolling(500, min_periods=200).rank(pct=True)
    early = lambda z, w: (z >= .5) & (w < 2); base = dict(call_on=early)
    V = {"weekday rule": base, "same size at every score": base | dict(steps=()), "double from .75 only": base | dict(steps=(.75,)), "size 1 2 3 4": base | dict(steps=(.6, .7, .8, .9)),
         "calls x VIX/median": base | dict(call_units=f((vix / med).clip(.5, 2))), "calls x median/VIX": base | dict(call_units=f((med / vix).clip(.5, 2))), "calls x realized/implied": base | dict(call_units=f((rv(21) / vix / .8).clip(.5, 2))), "calls x implied/realized": base | dict(call_units=f((.8 * vix / rv(21)).clip(.5, 2))),
         "calls half below 200-day avg": base | dict(call_units=np.where(up, 1, .5)), "calls none below 200-day avg": base | dict(call_units=np.where(up, 1, 0)), "calls half above 200-day avg": base | dict(call_units=np.where(up, .5, 1)), "calls half when VIX in top fifth": base | dict(call_units=np.where(f(q) > .8, .5, 1)), "calls half when VIX in low fifth": base | dict(call_units=np.where(f(q) < .2, .5, 1)),
         "spreads x VIX/median": base | dict(spread_units=f((vix / med).clip(.5, 2))), "spreads x median/VIX": base | dict(spread_units=f((med / vix).clip(.5, 2))), "spreads none below 200-day avg": base | dict(spread_units=np.where(up, 1, 0)), "spreads half below 200-day avg": base | dict(spread_units=np.where(up, 1, .5)), "spreads half": base | dict(spread_units=one / 2), "spreads x1.5": base | dict(spread_units=one * 1.5), "no spreads": base | dict(spread_units=one * 0)}
    show([b.row(k, lambda real, v=v: b.standard(real, **({"call_units": one} | v))) for k, v in V.items()])
    # drawdown brake and own-volatility scaling, applied to the account itself
    print("\nbrakes on the whole account (size cut as the account falls), at equal risk"); rows = []
    for nm, dd, to in (("none", 0, 1), ("half size at -20%", .2, .5), ("half size at -30%", .3, .5), ("quarter size at -30%", .3, .25), ("half size at -10%", .1, .5)):
        o = {"brake": nm}
        for era, (real, a, z_) in ERA.items():
            T, P = b.standard(real, call_on=early); i0, i1 = D.searchsorted(a), D.searchsorted(z_, "right"); m = ((T.day0 >= i0) & (T.day0 < i1)).to_numpy(); t = T[m].copy(); t["day0"] -= i0; t["day1"] -= i0; DD = D[i0:i1 + 12]; k = (t.day1 < len(DD)).to_numpy(); t = t[k].reset_index(drop=True); p = P[m][k]; lo, hi = .15, 5.
            for _ in range(11):
                lam = np.sqrt(lo * hi); e, X, _u = simulate(t, p, DD, start=1e5, call_share=.0075 * lam, spread_share=.08 * lam, cap_premium=min(.45 * max(lam, 1), .8), cap_spread=min(.4 * max(lam, 1), .8), stretch=3., ramp_dd=dd, ramp_to=to); v = e.pct_change().std() * 252 ** .5; lo, hi = (lo, lam) if v > VOL else (lam, hi)
            s = stats(e, X); o |= {f"SR {era}": s["Sharpe"], f"CAGR {era}": 100 * s["CAGR"], f"fall {era}": 100 * s["maxdd"]}
        rows.append(o)
    show(rows); print(f"{time.time() - t0:.0f}s")
