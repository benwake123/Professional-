"""Choose the trade for each market state on 1991-2010 only, then look at 2011-2022. Selection uses the average of neighbouring settings, so a lucky peak does not win."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from s97_sleeves import EX, streams, sr
from optedge.backtest.fast import barriers
pd.set_option("display.width", 230); T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); a, b = (yr >= 1991) & (yr <= 2010), (yr >= 2011) & (yr <= 2022); F = {s: lab.features(s, ohlc, cb).reindex(dates) for s in T}
grp = {s: F[s].state.replace({"panic": "fresh", "dip": "fresh"}).to_numpy() for s in T}; STATES = ("fresh", "stale", "up", "down"); X_, meta = {q: [] for q in STATES}, []
for name, (kind, side, legs) in S.items():
    for dte in (7, 14, 21, 30, 45):
        ex = np.array(EX[kind]); P = {}
        for s in T: V, E, ML, MG, K = T[s].paths(legs, dte); u = -E if kind == "debit" else E if kind == "credit" else ML; R, X = barriers(V, u, ex[:, 0], ex[:, 1], ex[:, 2].astype(int), np.ones(len(ex), int), .10 if kind == "credit" else .02, ex[:, 3].astype(int)); P[s] = (V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML)
        meta += [(name, kind, side, dte, *e) for e in ex]
        for q in STATES: X_[q].append(sum(streams(*P[s], grp[s] == q, 5) for s in T) / 10)
M = pd.DataFrame(meta, columns=["struct", "kind", "side", "dte", "tp", "sl", "tmax", "eod"]); out = {}
for z in (1, 0):
    print("\n####", "exits at the close" if z else "intraday target and stop"); tot = {n: 0 for n in ("top1", "top10", "top30")}
    for q in STATES:
        x = np.concatenate(X_[q], axis=1); i = np.flatnonzero(M.eod == z); m = M.iloc[i].copy(); m["d"], m["v"] = sr(x[a][:, i]), sr(x[b][:, i]); m["d"] = m.d.where(x[a][:, i].mean(0) > 0, -9)
        # smooth over neighbours: same structure, same or adjacent expiry, same exit family
        g = m.groupby(["struct", "tp", "sl", "tmax"]).d.transform("mean"); h = m.groupby(["struct", "dte", "tmax"]).d.transform("mean"); k = m.groupby(["kind", "dte", "tp", "sl", "tmax", "side"]).d.transform("mean"); m["sm"] = .4 * m.d + .2 * g + .2 * h + .2 * k; o = m.sort_values("sm", ascending=False); print(f"{q}: rank correlation design vs later {m.d.corr(m.v, method='spearman'):.2f}. Top choices"); print(o.head(5).round(2).to_string(index=False))
        for n, kk in (("top1", 1), ("top10", 10), ("top30", 30)): w = x[:, o.index[:kk]]; w = w / w[a].std(0); y = w.mean(1); y = y / y[a].std(); lam = max(sr(y[a, None])[0], 0); tot[n] = tot[n] + lam * y; print(f"     {n}: design {sr(y[a, None])[0]:.2f}  2011-2022 {sr(y[b, None])[0]:.2f}")
    for n, y in tot.items(): print(f"  ALL STATES {n}: design {sr(y[a, None])[0]:.2f}  2011-16 {sr(y[(yr >= 2011) & (yr <= 2016), None])[0]:.2f}  2017-22 {sr(y[(yr >= 2017) & (yr <= 2022), None])[0]:.2f}  2011-22 {sr(y[b, None])[0]:.2f}")
