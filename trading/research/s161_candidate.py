"""The candidate for version 3 against version 2: year by year, how sure is the difference, later fills, dearer options, small accounts, and three risk levels. Development years only."""
import time, sys; from bench import *; from joblib import Parallel, delayed; from s155_week_rule import week; from s147_bond_engine import bond_trades; from s157_combine import rule
ERA["M"] = (False, "2004-02-02", "2010-12-31")
def make(b, real, v3=True, mult=1.5, spread=1., share=.06, late=0, lift=.05, half=.015 / 88, bonds=None):
    if late: sc = b.sc; b.sc = {s: np.r_[np.full(late, -1.), v[:-late]] for s, v in sc.items()}
    if v3:
        t, p = bonds if bonds is not None else bond_trades(b, call=(3,), put=(), share=1., lift=lift, half=half); t = t.drop(columns="side", errors="ignore").assign(units=lambda d: d.units * share); out = b.standard(real, extra=[(t, p)], **rule(b, mult, spread))
    else: out = b.standard(real)
    if late: b.sc = sc
    return out
def year(e): y = e.resample("YE").last(); return pd.Series(100 * (y.to_numpy() / np.r_[e.iloc[0], y.to_numpy()[:-1]] - 1), y.index.year).round(0)
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); B1 = bond_trades(b, call=(3,), put=(), share=1.); LV = {"careful": ((.004, .05), (.45, .25, .95), .03), "standard": ((.0075, .08), (.45, .4, .95), .06), "aggressive": ((.0125, .1), (.45, .5, .95), .10)}; R = {}
    def acc(T, P, era, lv="standard", start=1e5): sh, cp, _ = LV[lv]; return b.account(T, P, era, 1., sh, cp, start)
    for lv, (_, _, bs) in LV.items():
        rows = []
        for v in (False, True):
            o = {"level": lv, "version": 3 if v else 2}
            for era, (real, *_) in ERA.items(): T, P = make(b, real, v, share=bs / {"careful": .004 / .0075, "standard": 1., "aggressive": .0125 / .0075}[lv], bonds=B1); e, X, U = acc(T, P, era, lv); s = stats(e, X); R[lv, v, era] = e; o |= {f"CAGR {era}": 100 * s["CAGR"], f"SR {era}": s["Sharpe"], f"fall {era}": 100 * s["maxdd"], f"worst day {era}": 100 * s["worst_day"], f"vol {era}": 100 * e.pct_change().std() * 252 ** .5, f"win% {era}": 100 * s["win"], f"use% {era}": 100 * U.use.mean()}
            rows.append(o)
        show(rows)
    print("\nyear by year, standard level"); print(pd.DataFrame({(("v3" if v else "v2")): pd.concat([year(R["standard", v, era]) for era in ERA]) for v in (False, True)}).T.astype(int).to_string())
    rng = np.random.default_rng(0); sr = lambda x: x.mean(-1) / x.std(-1) * 252 ** .5
    for era in ERA:
        x = pd.concat([R["standard", v, era].pct_change().fillna(0) for v in (False, True)], axis=1).to_numpy(); n = len(x); i = (rng.integers(0, n - 20, (5000, n // 20 + 1))[:, :, None] + np.arange(20)).reshape(5000, -1)[:, :n]; d = sr(x[i, 1]) - sr(x[i, 0]); q = sr(x[i, 1]); print(f"{era}: Sharpe v2 {sr(x[:, 0]):.2f}, v3 {sr(x[:, 1]):.2f} (90% range {np.quantile(q, .05):.2f} to {np.quantile(q, .95):.2f}); difference {d.mean():+.2f}, 90% range {np.quantile(d, .05):+.2f} to {np.quantile(d, .95):+.2f}, better in {100 * (d > 0).mean():.0f}% of reshuffles")
    rows = []
    for nm, k in (("as planned", {}), ("everything one day late", dict(late=1)), ("bond options 10% dearer, double spread", dict(lift=.10, half=.03 / 88)), ("no bonds", dict(share=0.)), ("bonds 9%", dict(share=.09))):
        o = {"what": nm}
        for era, (real, *_) in ERA.items(): T, P = make(b, real, True, **{**({} if "lift" in k else dict(bonds=B1)), **k}); e, X, _ = acc(T, P, era); s = stats(e, X); o |= {f"CAGR {era}": 100 * s["CAGR"], f"SR {era}": s["Sharpe"], f"fall {era}": 100 * s["maxdd"]}
        rows.append(o)
    for st in (2_000., 5_000., 10_000., 25_000., 1e6):
        o = {"what": f"start with ${st:,.0f}"}
        for era, (real, *_) in ERA.items(): T, P = make(b, real, True, bonds=B1); e, X, _ = acc(T, P, era, start=st); s = stats(e, X); o |= {f"CAGR {era}": 100 * s["CAGR"], f"SR {era}": s["Sharpe"], f"fall {era}": 100 * s["maxdd"]}
        rows.append(o)
    show(rows); print(f"{time.time() - t0:.0f}s")
