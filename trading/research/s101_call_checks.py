"""Three attempts to break the result 'buy calls the model likes, take +25%':
 1. hour-by-hour prices of 2025: does the daily short-cut reach the target more often than the real path did?
 2. exits decided only at the close (no intraday assumption at all), same machine-learning gate
 3. the same on REAL option quotes, 2011-2022
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from s97_sleeves import streams, sr
from optedge.backtest.fast import _leg, _smile, barriers
from optedge.backtest.costs import DELTA_EDGES, DTE_EDGES
te = DTE_EDGES.astype(float); INF = 99.
print("1. Target +25% on the premium: share of trades that reached it within 1, 3, 5 sessions, 2025")
Hh = pd.read_parquet("data/hourly_2025.parquet"); T, cb, vix, ohlc = lab.tapes(until="2025-12-19")
for sym in ("SPY", "QQQ"):
    h = Hh[Hh.sym == sym].set_index("ts"); v = Hh[Hh.sym == "^VIX"].set_index("ts"); vv = v.close.reindex(h.index, method="ffill"); t = T[sym]; D = t.dates; day = h.index.normalize(); k = pd.Series(t.P[:, 3], D); sc = (k / h.close.groupby(day).last()).reindex(day).to_numpy(); hi, op, cl = (h[c].to_numpy() * sc for c in ("high", "open", "close")); vc = cb.vix.reindex(D); dl = np.log(vv.to_numpy() / vc.reindex(day).to_numpy()); by = {d: np.flatnonzero(day == d) for d in np.unique(day)}
    for name, dte in (("call_30", 14), ("call_50", 14), ("call_30", 30)):
        V, E, ML, MG, KK = t.paths(S[name][2], dte); e = t.expiry(dte); dn = (D.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int); A, B, Cc = [], [], []
        for i in np.flatnonzero((D >= "2025-01-03") & (D <= "2025-12-10")):
            a = np.full(5, np.nan); b = np.full(5, np.nan); c5 = np.full(5, np.nan)
            for q in range(5):
                j = i + q + 1
                if j >= len(D) or D[j] not in by: continue
                best = -9; m0 = by[D[j]]
                for z, m in enumerate(m0):
                    Tj = (e[i] - dn[j] + .7 * (1 - (z + .5) / len(m0))) / 365; co = _smile(t.co, t.LV[j, 3] + dl[m], t.HT[j, 3] + dl[m], t.GAP[j - 1], t.LV[j, 3] + dl[m] - t.M5[j], t.SK[j - 1], t.TR[j - 1], Tj); mid, hs = _leg(hi[m], KK[i, 0], Tj, t.r[j], *co, t.co, 1, t.sp, DELTA_EDGES, te); best = max(best, (E[i] + mid - hs) / -E[i])
                a[q] = best; b[q] = max(V[i, q, 0], V[i, q, 1], V[i, q, 2]) / -E[i]; c5[q] = V[i, q, 3] / -E[i]
            A.append(a); B.append(b); Cc.append(c5)
        A, B, Cc = map(np.array, (A, B, Cc)); f = lambda x, n: 100 * (np.nanmax(x[:, :n], axis=1) >= .25).mean(); print(f"   {sym} {name} {dte}d: hourly path {f(A, 1):.0f}% {f(A, 3):.0f}% {f(A, 5):.0f}%   daily short-cut {f(B, 1):.0f}% {f(B, 3):.0f}% {f(B, 5):.0f}%   at closes only {f(Cc, 1):.0f}% {f(Cc, 3):.0f}% {f(Cc, 5):.0f}%")
e = pd.read_parquet("data/etf_ohlc.parquet"); e["up"] = e.high / e[["open", "close"]].max(axis=1) - 1; print("   suspicious highs (more than 4% above both open and close):", e[e.up > .04].groupby("sym").size().to_dict(), e[e.up > .04][["date", "sym", "up"]].round(3).head(12).to_string(index=False, header=False).replace("\n", "; "))
print("\n2. Gate + exits: annual Sharpe 1998-2022 by period (98-03, 04-10, 11-16, 17-22)"); T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); eras = [(1998, 2003), (2004, 2010), (2011, 2016), (2017, 2022)]; Q = pd.read_parquet("data/ml_scores.parquet"); Q = Q[Q.trade == "call30 14d tp25"]
def stream(st, dte, tp, sl, tm, eod, q, slip=.02):
    tot = 0
    for s in T:
        V, E, ML, MG, K = T[s].paths(S[st][2], dte); R, X = barriers(V, -E, np.array([tp]), np.array([sl]), np.array([tm]), np.array([1]), slip, np.array([eod])); sc = Q[Q.sym == s].set_index("date").score.reindex(dates).to_numpy(); tot = tot + streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, np.nan_to_num(sc, nan=-1) >= q, 5)[:, 0] / 10
    return tot
for st, dte in (("call_30", 14), ("call_40", 14), ("call_50", 14), ("call_30", 21), ("call_50", 30), ("cds_50_25", 14), ("cds_60_30", 14)):
    for tm in (5,): print(f"   {st:9} {dte}d hold<={tm}: " + "   ".join(f"{'close only' if z else 'intraday'} tp {tp}: {sr(x[yr >= 1998, None])[0]:.2f} (" + " ".join(f"{sr(x[(yr >= a) & (yr <= b), None])[0]:.2f}" for a, b in eras) + ")" for z in (0, 1) for tp in (.25, .5) for x in [stream(st, dte, tp, INF, tm, z, .5)]))
print("\n3. REAL quotes 2011-2022, exits at the close, same gate"); par = pd.concat([pd.read_parquet(f"data/panel_{s}_modern.parquet") for s in ("SPY", "QQQ")]); par = par[(par.date >= "2011-01-01") & (par.date <= "2022-12-31")]; pc = [f"pnl{h}" for h in range(1, 8)]; SC = Q.set_index(["date", "sym"]).score
for theirs, mine in (("long_call_25", "call_30"), ("long_call_35", "call_30"), ("long_call_50", "call_50"), ("call_debit_50_25", "cds_50_25")):
    d = par[(par.struct == theirs) & (par.bucket == "w2")].copy(); Z = np.repeat(d[pc].to_numpy()[:, :, None], 4, axis=2).astype(np.float32); R, X = barriers(Z, d.maxloss.to_numpy(), np.array([.25]), np.array([INF]), np.array([5]), np.array([1]), 0., np.array([1])); d["r"] = R[:, 0] / d.maxloss.to_numpy(); d["score"] = SC.reindex(pd.MultiIndex.from_frame(d[["date", "sym"]])).to_numpy(); d["mid3"] = (d.date.dt.year - 2011) // 3
    g = pd.cut(d.score, [0, .33, .5, .67, .8, 1.01]); print(f"   {theirs}: avg % by score band", (100 * d.groupby(g, observed=True).r.mean()).round(1).to_dict(), "win%", (100 * d.groupby(g, observed=True).r.agg(lambda x: (x > 0).mean())).round(0).to_dict(), "| score>=.5 by 3-year block:", (100 * d[d.score >= .5].groupby("mid3").r.mean()).round(1).to_dict())
