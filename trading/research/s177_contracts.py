"""After the test: calls have been 10 to 20% dearer since 2023, mostly the far ones. Is the 20-delta call still the right contract? Other strikes and call spreads on real quotes in every year since 2011.
Builds two panels (2011-2025 from the archive, 2026 from the evening chains) in the format of the other panels; `python research/s177_contracts.py build`, then without argument."""
import sys, time; from v3 import *; from joblib import Parallel, delayed
C = {f"call {d}": [(1, 1, d / 100, 1)] for d in (10, 15, 20, 30, 40, 50, 60, 70, 80)} | {f"call spread {a}/{b}": [(1, 1, a / 100, 1), (-1, 1, b / 100, 1)] for a, b in ((35, 10), (40, 20), (50, 20), (50, 30), (60, 30), (70, 40))}
PS = {f"put spread {a}/{b}": [(-1, -1, a / 100, 1), (1, -1, b / 100, 1)] for a, b in ((10, 3), (20, 5), (25, 10), (35, 15), (50, 25))}
WHY = "after the test of version 3: other contracts on all years"; F = ("data/s177_hist.parquet", "data/s177_26.parquet")
def hist(s):
    import callgate as g; from optedge.backtest import structures as st_
    g.st.BUCKETS["w3"] = (21, 17, 26); P = g.real_shapes(C | PS, f"data/s177_{s}.parquet", (s,), ("w1", "w3"), until="2025-12-31", unlock=WHY); return P
def y26(a):
    from real26 import Market; from optedge.rules import Engine; s, names = a; M = Market(s, "2026-01-01", "2026-12-22", WHY); out = []
    for nm in names:
        for b, dd in (("w1", (8, 7, 11)), ("w3", (21, 17, 26))):
            eng = Engine("spreads" if b == "w1" else "calls", nm, tuple((C | PS)[nm]), dd, .5, .6, "premium", 5)
            for d in M.days:
                from optedge.live import desk; from optedge.rules import SPREADS; e = desk.pick_expiry(M.C[d].listed, M.C[d].session, SPREADS if b == "w1" else eng); x = M.open(d, eng, e) if e else None
                if x is None: continue
                legs, c, e = x; v = pd.Series(M.follow(d, legs, c, e, 10)).bfill().to_numpy(); out.append({"date": d, "sym": s, "struct": nm, "bucket": b, "dte": (pd.Timestamp(e) - d).days, "entry": c["entry"], "maxloss": c["maxloss"], "spot": float(M.px[d]), **{f"pnl{h + 1}": v[h] for h in range(10)}})
    return pd.DataFrame(out)
def stream(b, p, on, credit, ex, hold, cap=5):
    """(daily result of a ladder per dollar at risk, results of the trades) for one ETF's panel."""
    V = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = np.abs(p.entry.to_numpy(float)) if credit else ml; R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), np.array([ex[0]]), np.array([ex[1]]), np.array([hold]), np.ones(1, int), 0., np.ones(1, int)); R, X = R[:, 0].astype(float), X[:, 0].astype(int); ok = on & np.isfinite(R) & np.isfinite(ml) & (ml > .02) & (X > 0); n = len(V); d = np.zeros(n + 12); r = np.full(n, np.nan); ends = []
    for i in np.flatnonzero(ok):
        ends = [e for e in ends if e > i]
        if len(ends) >= cap: continue
        ends.append(i + X[i]); v = np.r_[0., np.where(np.isfinite(V[i, :X[i]]), V[i, :X[i]], 0.)]; v[-1] = R[i]; d[i + 1:i + X[i] + 1] += np.diff(v) / ml[i]; r[i] = R[i] / ml[i]
    return d[:n], r
ERAS = (("11-16", "2011", "2016"), ("17-22", "2017", "2022"), ("23-25", "2023", "2025"), ("26", "2026", "2026"))
if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) > 1:
        H1 = Parallel(2)(delayed(hist)(s) for s in ("SPY", "QQQ")); pd.concat(H1).to_parquet(F[0]); print(len(pd.concat(H1)), f"{time.time() - t0:.0f}s"); nm = list(C | PS); Y = Parallel(12)(delayed(y26)((s, nm[k::6])) for s in ("SPY", "QQQ") for k in range(6)); pd.concat(Y).to_parquet(F[1]); print(len(pd.concat(Y)), f"{time.time() - t0:.0f}s"); sys.exit()
    W = {k: World(k) for k in ("dev", "2023", "2026")}; H1, Y = pd.read_parquet(F[0]), pd.read_parquet(F[1]); q = {}
    for w, P in (("dev", H1[H1.date <= "2022-12-31"]), ("2023", H1[H1.date >= "2022-12-01"]), ("2026", Y)): q[w] = {k: g.drop_duplicates("date").set_index("date").reindex(W[w].D) for k, g in P.groupby(["sym", "struct", "bucket"])}
    sh = lambda x: x.mean() / x.std() * 252 ** .5
    for title, sel in (("filter days (score >= 0.50)", lambda b, s: b.sc[s] >= .5), ("hungry filter days", lambda b, s: (b.sc[s] >= .5) & (b.size > 1)), ("every day", lambda b, s: b.sc[s] >= 0)):
        rows = []
        for nm in C:
            for bk in ("w3", "w1"):
                o = {"contract": nm, "expiry": bk}; allr = []
                for e, a, z in ERAS:
                    w = "dev" if a < "2023" else "2023" if a == "2023" else "2026"; b = W[w]; x = [stream(b, q[w][s, nm, bk], sel(b, s), False, (.5, .6), 5) for s in ("SPY", "QQQ")]; m = (b.D >= a) & (b.D < str(int(z) + 1)); d = sum(k[0] for k in x)[m] / 2; r = np.concatenate([k[1][m] for k in x]); r = r[np.isfinite(r)]; o |= {f"SR {e}": sh(d), f"avg {e}": 100 * r.mean(), f"win {e}": 100 * (r > 0).mean()}; allr.append(d / d.std())
                o["SR 11-26"] = sh(np.concatenate(allr)); o["SR 23-26"] = sh(np.concatenate(allr[2:])); rows.append(o)
        print(f"\n{title}"); D = pd.DataFrame(rows); print(D.round({c: 2 if c.startswith("SR") else 0 for c in D.columns[2:]}).to_string(index=False))
    print(f"{time.time() - t0:.0f}s")
