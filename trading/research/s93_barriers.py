"""Take-profit bigger than the stop: does it pay, in which market state, with which option? Holds of 1 to 10 sessions, 1991-2022, today's costs.

Units: debit trades in multiples of the premium, credit trades in multiples of the credit, risk reversals in multiples of the most they can lose.
"""
import sys, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from optedge.backtest.fast import barriers
INF = 99.
C, P = 1, -1; S = {}
for d in (30, 40, 50, 60, 70, 80): S[f"call_{d}"] = ("debit", "bull", [(1, C, d / 100, 1)]); S[f"put_{d}"] = ("debit", "bear", [(1, P, d / 100, 1)])
for a, b in ((30, 15), (40, 20), (50, 25), (60, 30), (60, 40), (70, 30), (70, 40), (80, 50)): S[f"cds_{a}_{b}"] = ("debit", "bull", [(1, C, a / 100, 1), (-1, C, b / 100, 1)]); S[f"pds_{a}_{b}"] = ("debit", "bear", [(1, P, a / 100, 1), (-1, P, b / 100, 1)])
for a, b in ((10, 3), (15, 5), (20, 10), (25, 10), (30, 15), (35, 10), (40, 20), (50, 25), (50, 10)): S[f"pcs_{a}_{b}"] = ("credit", "bull", [(-1, P, a / 100, 1), (1, P, b / 100, 1)]); S[f"ccs_{a}_{b}"] = ("credit", "bear", [(-1, C, a / 100, 1), (1, C, b / 100, 1)])
for c, p in ((25, 30), (35, 35), (50, 50), (50, 30)): S[f"rr_{c}_{p}_10"] = ("rr", "bull", [(1, C, c / 100, 1), (-1, P, p / 100, 1), (1, P, .10, 1)]); S[f"brr_{c}_{p}_10"] = ("rr", "bear", [(1, P, c / 100, 1), (-1, C, p / 100, 1), (1, C, .10, 1)])
S["straddle"] = ("debit", "vol", [(1, C, .5, 1), (1, P, .5, 1)]); S["strangle_25"] = ("debit", "vol", [(1, C, .25, 1), (1, P, .25, 1)])
for a, b in ((10, 3), (15, 5), (20, 7), (30, 10)): S[f"ic_{a}_{b}"] = ("credit", "vol", [(-1, P, a / 100, 1), (1, P, b / 100, 1), (-1, C, a / 100, 1), (1, C, b / 100, 1)])
GRID = {"debit": ([.25, .5, .75, 1., 1.5, 2., INF], [.25, .35, .5, .7, INF]), "credit": ([.25, .5, .75, .9, INF], [1., 2., 3., 5., INF]), "rr": ([.1, .2, .3, .5, 1., INF], [.1, .2, .3, .5, INF])}
DTE = (7, 14, 21, 30, 45); TM = (3, 5, 7, 10)

if __name__ == "__main__":
    t0 = time.time(); T, cb, vix, ohlc = lab.tapes(); F = {s: lab.features(s, ohlc, cb).reindex(T[s].dates) for s in T}; rows = []
    G = {k: np.array([(a, b, t, h, z) for a, b in itertools.product(*GRID[k]) for t in TM for h in (1, 3) for z in (0, 1)]) for k in GRID}
    for name, (kind, side, legs) in S.items():
        for dte in DTE:
            Rs, Xs, st, er, dt = [], [], [], [], []
            for s in T:
                V, E, ML, MG, K = T[s].paths(legs, dte); u = -E if kind == "debit" else E if kind == "credit" else ML; g = G[kind]
                R, X = barriers(V, u, g[:, 0], g[:, 1], g[:, 2].astype(int), g[:, 3].astype(int), .10 if kind == "credit" else .02, g[:, 4].astype(int)); Rs.append(R / ML[:, None]); Xs.append(X); st.append(F[s].state.to_numpy()); dt.append(T[s].dates.year.to_numpy())
            R, X, st, y = np.vstack(Rs), np.vstack(Xs).astype(float), np.concatenate(st), np.concatenate(dt)
            grp = pd.Series(st).map({"panic": "fresh", "dip": "fresh"}).fillna(pd.Series(st)).to_numpy()
            for q in ("fresh", "up", "stale", "down"):
                m = (grp == q) & (y >= 1991) & np.isfinite(R).all(1); r, x, yy = R[m], X[m], y[m]; mu, sd = r.mean(0), r.std(0); win = (r > 0).mean(0); era = np.array([r[(yy >= int(a)) & (yy <= int(b))].mean(0) for _, a, b in lab.ERAS]); aw = np.where(r > 0, r, 0).sum(0) / np.maximum((r > 0).sum(0), 1); al = np.where(r <= 0, r, 0).sum(0) / np.maximum((r <= 0).sum(0), 1)
                for j in range(r.shape[1]): rows.append((name, kind, side, dte, q, *G[kind][j], len(r), 100 * win[j], 100 * mu[j], 100 * aw[j], 100 * al[j], x[:, j].mean(), mu[j] / sd[j] * np.sqrt(252 / max(x[:, j].mean(), 1)), *(100 * era[:, j])))
    D = pd.DataFrame(rows, columns=["struct", "kind", "side", "dte", "state", "tp", "sl", "tmax", "hmin", "eod", "n", "win%", "avg%", "avgwin%", "avgloss%", "held", "SR", "e91", "e01", "e11", "e17"]); D["worst"] = D[["e91", "e01", "e11", "e17"]].min(axis=1); D.to_parquet("data/barriers.parquet"); print(len(D), "cells", f"{time.time() - t0:.0f}s")
