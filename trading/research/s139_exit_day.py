"""In early in the week, out when? And which strike and expiry? SPY, QQQ on real quotes 2011-2022 with and without the filter, and on model quotes 1998-2010. Sharpe ratio of a ladder of equal bets (percent of premium), so sizes do not matter."""
import time; from bench import *
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); d = np.minimum(b.dow, 4); yr = b.yr; to = {"5 sessions": np.full(len(d), 5), "by Friday": np.array([4, 3, 2, 1, 5])[d], "by Thursday": np.array([3, 2, 1, 5, 4])[d], "3 sessions": np.full(len(d), 3), "4 sessions": np.full(len(d), 4), "8 sessions": np.full(len(d), 8)}
    def ladder(real, struct, dte, bucket, exits, hold, days, filt):
        tot = 0.; a = []
        for s in ("SPY", "QQQ"):
            V, R, X, ml, u, sc_ = b.results(s, real, CALL, struct, dte, bucket, exits); n = len(d); j = np.arange(n); h = hold - 1; r, x = R[j, h], X[j, h]; m = (np.isin(d, days)) & np.isfinite(r) & np.isfinite(ml) & (x > 0) & ((yr >= 2011) if real else (yr >= 1998) & (yr <= 2010)) & ((b.sc[s] >= .5) if filt else True); w = 1. / ml; pnl = np.zeros(n + 12)
            for i in np.flatnonzero(m):
                p = np.r_[V[i, :x[i] - 1], r[i]] * w[i]; pnl[i + 1:i + 1 + x[i]] += np.diff(np.r_[0., p])
            tot = tot + pnl[:n]; a.append(r[m] * w[m])
        a = np.concatenate(a); y = (yr >= 2011) if real else (yr >= 1998) & (yr <= 2010); z = tot[y]; o = [z.mean() / z.std() * 252 ** .5, 100 * a.mean(), 100 * (a > 0).mean()]
        if real: o += [tot[(yr >= p) & (yr <= q)].mean() / tot[(yr >= p) & (yr <= q)].std() * 252 ** .5 for p, q in ((2011, 2016), (2017, 2022))]
        return o
    C = ["SR", "avg%", "win%", "SR 11-16", "SR 17-22"]; rows = []
    for dn, days in (("Mon+Tue", (0, 1)), ("Mon-Wed", (0, 1, 2)), ("every day", (0, 1, 2, 3, 4))):
        for hn, h in to.items():
            if dn == "every day" and "by" in hn: continue
            for filt in (True, False): rows.append({"enter": dn, "out": hn, "filter": filt, **dict(zip([c + " R" for c in C], ladder(True, 20, 21, "w3", (.5, .6), h, days, filt))), **dict(zip(["SR M", "avg% M", "win% M"], ladder(False, 20, 21, "w3", (.5, .6), h, days, filt)))})
    print("20-delta calls three weeks out, +50 / -60"); show(rows); rows = []
    for dl in (15, 20, 25, 30, 40):
        for bk, dte in (("w1", 7), ("w2", 14), ("w3", 21), ("m1", 31)):
            for hn in ("5 sessions", "by Friday"): rows.append({"delta": dl, "expiry": bk, "out": hn, **dict(zip([c + " R" for c in C], ladder(True, dl, dte, bk, (.5, .6), to[hn], (0, 1), True))), **dict(zip(["SR M", "avg% M", "win% M"], ladder(False, dl, dte, bk, (.5, .6), to[hn], (0, 1), True)))})
    print("\nstrike and expiry, entered Monday or Tuesday, with the filter"); show(rows); rows = []
    for tg in (.25, .35, .5, .75, 1., 99.):
        for sp in (.4, .6, 99.): rows.append({"target": tg, "stop": sp, **dict(zip([c + " R" for c in C], ladder(True, 20, 21, "w3", (tg, sp), to["by Friday"], (0, 1, 2), True))), **dict(zip(["SR M", "avg% M", "win% M"], ladder(False, 20, 21, "w3", (tg, sp), to["by Friday"], (0, 1, 2), True)))})
    print("\ntarget and stop, entered Monday to Wednesday, out by Friday"); show(rows); print(f"{time.time() - t0:.0f}s")
