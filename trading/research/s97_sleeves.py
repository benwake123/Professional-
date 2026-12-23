"""Every trade type as a daily-marked income stream, per market state. One new trade per ETF and day, equal risk, marked at each close at liquidation value.
Sharpe here is of the whole calendar stream (idle days count), so sleeves can be added up: independent sleeves add in squares."""
import sys, time, itertools, numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from optedge.backtest.fast import barriers
INF = 99.
EX = {"credit": [(a, b, t, z) for a in (.25, .5, .75, .9) for b in (1., 1.5, 2., 3., 5., INF) for t in (5, 10) for z in (0, 1)], "debit": [(a, b, t, z) for a in (.25, .5, 1., 2., INF) for b in (.35, .5, .7, INF) for t in (5, 10) for z in (0, 1)], "rr": [(a, b, t, z) for a in (.1, .2, .3, .5, INF) for b in (.2, .3, .5, INF) for t in (5, 10) for z in (0, 1)]}


@njit(parallel=True, cache=True)
def streams(C, R, X, ml, ok, cap):
    """Daily P&L per unit of risk of a ladder: C closes, R exit value, X exit session (all dollars), ok[i] trade allowed. At most `cap` open."""
    n, G = R.shape; H = C.shape[1]; out = np.zeros((n, G), np.float32)
    for g in prange(G):
        ends = np.zeros(64, np.int64); k = 0
        for i in range(n):
            if not ok[i] or not np.isfinite(R[i, g]) or X[i, g] == 0: continue
            live = 0
            for q in range(k):
                if ends[q] > i: ends[live] = ends[q]; live += 1
            k = live
            if k >= cap: continue
            x = X[i, g]; ends[k] = i + x; k += 1; prev = 0.
            for h in range(x):
                v = R[i, g] if h + 1 == x else C[i, h]
                if not np.isfinite(v): v = prev * ml[i]
                v = max(v / ml[i], -1.05); out[i + h + 1, g] += v - prev; prev = v
    return out


def sr(x): s = x.std(0); return np.where(s > 0, x.mean(0) / np.where(s > 0, s, 1) * np.sqrt(252), 0)


if __name__ == "__main__":
    t0 = time.time(); T, cb, vix, ohlc = lab.tapes(); F = {s: lab.features(s, ohlc, cb).reindex(T[s].dates) for s in T}; D = T["SPY"].dates; assert (D == T["QQQ"].dates).all(); yr = D.year.to_numpy(); eras = [(yr >= int(a)) & (yr <= int(b)) for _, a, b in lab.ERAS]; full = yr >= 1991; rows = []
    grp = {s: F[s].state.replace({"panic": "fresh", "dip": "fresh"}).to_numpy() for s in T}
    for name, (kind, side, legs) in S.items():
        for dte in (7, 14, 21, 30, 45):
            ex = np.array(EX[kind]); P = {}
            for s in T:
                V, E, ML, MG, K = T[s].paths(legs, dte); u = -E if kind == "debit" else E if kind == "credit" else ML; R, X = barriers(V, u, ex[:, 0], ex[:, 1], ex[:, 2].astype(int), np.ones(len(ex), int), .10 if kind == "credit" else .02, ex[:, 3].astype(int)); P[s] = (V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML)
            for q in ("fresh", "stale", "up", "down"):
                x = sum(streams(*P[s][:3], P[s][3], grp[s] == q, 5) for s in T) / 10
                a = sr(x[full]); e = np.array([sr(x[m]) for m in eras]); mu = x[full].mean(0) * 252; wd = x.min(0); act = (x[full] != 0).mean(0)
                for g in range(len(ex)): rows.append((name, kind, side, dte, q, *ex[g], a[g], *e[:, g], 100 * mu[g], 100 * wd[g], act[g]))
    A = pd.DataFrame(rows, columns=["struct", "kind", "side", "dte", "state", "tp", "sl", "tmax", "eod", "SR", "e91", "e01", "e11", "e17", "mean%", "worst day%", "active"]); A["worst"] = A[["e91", "e01", "e11", "e17"]].min(axis=1); A.to_parquet("data/sleeves.parquet"); print(len(A), f"{time.time() - t0:.0f}s"); pd.set_option("display.width", 250)
    for z in (1, 0):
        print("\n####", "close-only exits" if z else "intraday target and stop")
        for q in ("fresh", "stale", "up", "down"):
            d = A[(A.state == q) & (A.eod == z)]; print(f"== {q}: {100 * (d.worst > 0).mean():.0f}% positive in all eras"); print(d.sort_values("SR", ascending=False).drop_duplicates(["struct", "dte"]).head(9).round(2).to_string(index=False))
