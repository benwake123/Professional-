"""TLT puts over the first sessions of a month after stocks beat bonds: neighbours of every choice, dearer options, placebo dates, and the size of the gain in the account. Development years only."""
import time; from v3 import *; from s169_last_choices import gap, ahead; from s147_bond_engine import bond_trades; from joblib import Parallel, delayed
ERA["M"] = (False, "2004-02-02", "2010-12-31")
def prices():
    X = pd.read_parquet("data/r3_assets.parquet"); return X[X.date <= "2022-12-31"].pivot(index="date", columns="sym", values="adj_close")[["TLT", "SPY"]].dropna()
def cond(X, day=15, least=0., kind="lead"):
    D = X.index; s, b = X.SPY.to_numpy(), X.TLT.to_numpy(); e = np.flatnonzero(np.r_[D.month[1:] != D.month[:-1], False]); o = {}
    for a, z in zip(e[:-1], e[1:]):
        j = min(a + day, z); o[D[z]] = {"lead": s[j] / s[a] - b[j] / b[a] > least, "stocks up": s[j] > s[a], "bonds down": b[j] < b[a], "bonds rose late": b[z] / b[z - 5] - 1 > least, "all": True}[kind]
    return o
def one(nm, o):
    w = World("dev"); X = prices(); q, u = bond_trades(w, call=(), put=o.get("put", (0,)), share=0., put_share=1., leave=o.get("leave", 5), **{"delta": .6, "want": 14, **o.get("opt", {})}); D = w.D; A = cond(X, **o.get("cond", {})); e = pd.Series(sorted(A)); ref = [e[e <= D[j]].iloc[-1] if (e <= D[j]).any() else None for j in q.day0]; k = np.array([A.get(x, False) for x in ref]); q, u = q[k], u[k]; r = u[np.arange(len(q)), (q.day1 - q.day0).to_numpy() - 1] / q.cost.to_numpy(); y = D[q.day0].year; f = lambda a, z: 100 * r[(y >= a) & (y <= z)].mean()
    return {"variant": nm, "n": len(r), "avg%": 100 * r.mean(), "won%": 100 * (r > 0).mean(), "t": r.mean() / r.std() * len(r) ** .5, "Sharpe alone": r.mean() / r.std() * (len(r) / 18.9) ** .5, "04-10": f(2004, 2010), "11-16": f(2011, 2016), "17-22": f(2017, 2022)}
G = [("60 delta, 14 days, lead at day 15, 5 sessions", {})] + [(f"lead measured at day {d}", dict(cond=dict(day=d))) for d in (8, 10, 12, 13, 17, 19, 30)] + [(f"lead of at least {100 * x:g} points", dict(cond=dict(least=x))) for x in (-.02, .01, .02, .03)] + [("every month", dict(cond=dict(kind="all"))), ("stocks up by day 15", dict(cond=dict(kind="stocks up"))), ("bonds down by day 15", dict(cond=dict(kind="bonds down"))), ("bonds rose in the last 5 sessions", dict(cond=dict(kind="bonds rose late")))]
G += [(f"sold after {n} sessions", dict(leave=n)) for n in (2, 3, 4, 6, 7, 8)] + [(f"{int(100 * d)} delta, {w} days", dict(opt=dict(delta=d, want=w))) for d in (.35, .5, .75) for w in (9, 14, 21)] + [("options 10% dearer, double spread", dict(opt=dict(lift=.1, half=.03 / 88))), ("stop -50%", dict(opt=dict(stop=.5))), ("take profit +100%", dict(opt=dict(tgt=1.)))]
G += [(f"PLACEBO: bought {n} sessions after month-end", dict(put=(n,), leave=n + 5)) for n in (5, 8, 11)]
if __name__ == "__main__": t0 = time.time(); show(Parallel(12)(delayed(one)(*g) for g in G)); print(f"{time.time() - t0:.0f}s")
