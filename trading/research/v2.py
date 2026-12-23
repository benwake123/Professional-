"""Trade list of the second strategy, on real quotes where they exist (2011-2022) and on model quotes before.
Every day at the close, for SPY and QQQ: score >= .5 -> buy calls, else sell a small put spread. Prices are scaled to today's share prices so that contract sizes are realistic."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from callgate import *; from optedge.backtest.ladder import CALL, SPREAD, simulate, stats
TODAY = {"SPY": 690., "QQQ": 620., "SPX": 6900., "NDX": 25500.}; H = 10
CALL_LEG = lambda d: [(1, 1, d / 100, 1)]
def SPREAD_LEGS(a, b): return [(-1, -1, a / 100, 1), (1, -1, b / 100, 1)]


def trades(B, sc, real, call=(20, 21, "w3"), spread=((10, 3), 7, "w1"), call_exit=(.5, .6, 5, 1), spread_exit=(.9, 2., 10, 1), cut=.5, cap=5, steps=(.67, .8), syms=("SPY", "QQQ"), panel=None, cost_mult=1., first=None, last=None, fee=0.):
    """One row per possible trade. real: use the archive's quotes; else the price model. At most `cap` open per ETF and kind (one new trade a day, so a ladder)."""
    out, paths = [], []; ce, se = np.array([[*call_exit, 1]], float), np.array([[*spread_exit, 1]], float)
    for s in syms:
        px = B.ohlc[lab.INDEX[s]].close.reindex(B.dates).to_numpy()
        for kind in (CALL, SPREAD):
            ok = (sc[s] >= cut) if kind == CALL else (sc[s] >= 0) & (sc[s] < cut)
            if real:
                k = (s, f"call_{call[0]}", call[2]) if kind == CALL else (s, f"ps_{spread[0][0]}_{spread[0][1]}", spread[2]); p = panel[k]; V = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = ml if kind == CALL else np.abs(p.entry.to_numpy(float)); scale = TODAY[s] / p.spot.to_numpy(float); slip = 0.
            else:
                V4, E, ml, _, _ = B.T[s].paths(CALL_LEG(call[0]) if kind == CALL else SPREAD_LEGS(*spread[0]), call[1] if kind == CALL else spread[1], H=H, cross=cost_mult); V = V4[:, :, 3].astype(float); u = np.abs(E); scale = TODAY[s] / px; slip = .02 if kind == CALL else .1
            G = ce if kind == CALL else se; R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), slip, np.ones(1, int)); ok = ok & np.isfinite(R[:, 0]) & np.isfinite(ml) & (X[:, 0] > 0); i = np.flatnonzero(ok); ends = []
            keep = []
            for j in i:
                ends = [e for e in ends if e > j]
                if len(ends) < cap: ends.append(j + X[j, 0]); keep.append(j)
            i = np.array(keep, int); x = X[i, 0].astype(int); P = V[i].copy(); P[np.arange(len(i)), x - 1] = R[i, 0]; P = np.where(np.isfinite(P), P, 0.); P = np.maximum(P, -1.02 * ml[i, None]); units = 1. + sum((sc[s][i] >= c).astype(float) for c in steps) if kind == CALL else np.ones(len(i))
            out.append(pd.DataFrame({"day0": i, "day1": i + x, "sym": s, "kind": kind, "units": units, "score": sc[s][i], "cost": 100 * ml[i] * scale[i], "credit": 100 * np.abs(u[i]) * scale[i]})); paths.append(100 * P * scale[i, None])
    T = pd.concat(out).reset_index(drop=True); P = np.vstack(paths); T["date"] = B.dates[T.day0]; o = np.lexsort((T.kind, -T.score.to_numpy(), T.day0)); T, P = T.iloc[o].reset_index(drop=True), P[o]; m = np.ones(len(T), bool)
    if first: m &= (T.date >= first).to_numpy()
    if last: m &= (T.date <= last).to_numpy()
    return T[m].reset_index(drop=True), P[m]


def panels(path="data/real_grid.parquet", dates=None): P = pd.read_parquet(path); return {k: q.drop_duplicates("date").set_index("date").reindex(dates) for k, q in P.groupby(["sym", "struct", "bucket"])}


if __name__ == "__main__":
    pd.set_option("display.width", 230); B = Book(); sc, d = pd.read_pickle("data/score3.pkl"); assert d.equals(B.dates); R = panels(dates=B.dates); D = B.dates; rows = []
    cuts = {"model 1998-2010": (False, "1998-01-01", "2010-12-31"), "REAL 2011-2022": (True, "2011-01-03", "2022-12-23")}
    for cs, ss in ((.02, 0.), (0., .1), (.01, .1), (.015, .1), (.02, .1), (.03, .1), (.04, .1), (.03, .15), (.05, .15)):
        for nm, (real, a, b) in cuts.items():
            T, P = trades(B, sc, real, panel=R, first=a, last=b); i0, i1 = D.searchsorted(a), D.searchsorted(b, "right"); T["day0"] -= i0; T["day1"] -= i0; e, X, U = simulate(T, P, D[i0:i1 + 12], start=100_000., call_share=cs / 2, spread_share=ss); s = stats(e, X); rows.append({"calls (avg)": cs, "spreads": ss, "period": nm, **{k: round(100 * v, 1) if k in ("CAGR", "vol", "maxdd", "worst_day", "win") else round(v, 2) for k, v in s.items()}, "avg use %": round(100 * U.use.mean(), 0), "avg open": round(U.open.mean(), 1)})
    print(pd.DataFrame(rows).sort_values(["period", "calls (avg)", "spreads"]).to_string(index=False))
