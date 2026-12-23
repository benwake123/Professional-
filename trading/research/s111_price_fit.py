"""Last step of the price model: make it unbiased in DOLLARS where the strategies trade. A volatility fit can be right on average and still price a 9-day call 5% too
cheap and a 4-day call 8% too dear, which would flatter every trade that buys one and sells it as the other. Volatility follows trading days: a 7-day option bought
on Friday has 5 sessions left, a 4-day option on Monday has 4. So the level and the two slopes are pinned to real average prices expiry by expiry, on 2011-2022 quotes."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from numba import njit, prange
from scipy.optimize import least_squares
from optedge.backtest.fast import KNOTS, _iv, _smile, _n
Q = pd.read_parquet("data/wing_quotes.parquet"); Q["date"] = pd.to_datetime(Q.d, unit="D"); Q["dd"] = (Q["T"] * 365).round().astype(int); Q = Q[Q.dd.between(1, 55) & Q.x.between(-3.2, 1.8)]; W = json.load(open("data/smile_wings.json"))
for s in W:
    W[s]["coef"][0][0] -= W[s].pop("lev", 0.); W[s]["coef"][0][3] -= W[s].pop("tilt", 0.)
    for k in ("up", "dn", "pin"): W[s].pop(k, 0)
    W[s]["q"] = .015 if s == "SPY" else .007
json.dump(W, open("data/smile_wings.json", "w")); T, cb, vix, ohlc = lab.tapes(); etf = pd.read_parquet("data/bars.parquet")


@njit(parallel=True)
def prices(S, K, TT, r, lv, ht, gap, fh, sk, tr, cp, co):
    o = np.empty(len(S))
    for i in prange(len(S)): a, b, c = _smile(co, lv[i], ht[i], gap[i], fh[i], sk[i], tr[i], TT[i]); F = S[i] * np.exp((r[i] - co[3, 4]) * TT[i]); v = _iv(K[i], F, TT[i], a, b, c, co) * np.sqrt(TT[i]); d = (np.log(F / K[i]) + .5 * v * v) / v; o[i] = np.exp(-r[i] * TT[i]) * cp[i] * (F * _n(cp[i] * d) - K[i] * _n(cp[i] * (d - v)))
    return o


XB = [-3.2, -2.5, -2, -1.5, -1, -.5, 0, .35, .7, 1.1, 1.8]
for s in ("SPY", "QQQ"):
    t = T[s]; q = Q[Q.sym == s].copy(); i = t.dates.get_indexer(q.date); q = q[i >= 0]; i = i[i >= 0]; S = etf[etf.sym == s].set_index("date").close.reindex(q.date).to_numpy(); ok = np.isfinite(t.LV[i, 3] + t.HT[i, 3] + t.GAP[i] + t.M5[i] + S); q, i, S = q[ok], i[ok], S[ok]; mid = .5 * (q.bid + q.ask).to_numpy(float); xb = pd.cut(q.x, XB); co = t.co.copy()
    f = lambda co, w: prices(S[w], q.k.to_numpy(float)[w], q["T"].to_numpy(float)[w], t.r[i[w]], t.LV[i[w], 3], t.HT[i[w], 3], t.GAP[i[w]], t.LV[i[w], 3] - t.M5[i[w]], t.SK[i[w]], t.TR[i[w]], q.cp.to_numpy(float)[w], co); every = np.ones(len(q), bool)
    def table(co): return (pd.Series(f(co, every) / S, q.index).groupby([xb.astype(str), pd.cut(q.dd, [0, 1, 2, 4, 7, 9, 11, 14, 21, 30, 55]).astype(str)]).mean() / pd.Series(mid / S, q.index).groupby([xb.astype(str), pd.cut(q.dd, [0, 1, 2, 4, 7, 9, 11, 14, 21, 30, 55]).astype(str)]).mean()).unstack().reindex(index=[str(c) for c in xb.cat.categories], columns=[str(c) for c in pd.cut(q.dd, [0, 1, 2, 4, 7, 9, 11, 14, 21, 30, 55]).cat.categories]).round(3)
    print(f"{s}: model price / real price by strike (rows, deviations from the money) and days to expiry, before"); print(table(co).to_string())
    for j, k in enumerate(KNOTS):
        near = np.abs(q.dd.to_numpy() - k) <= (0 if k <= 11 else 1 if k == 14 else 3 if k < 40 else 8); g = xb[near].astype(str); den = pd.Series(mid[near] / S[near], q.index[near]).groupby(g).mean(); n = g.value_counts(); use = n.index[n >= 60]
        if near.sum() < 400: print("few quotes at", k, near.sum()); continue
        def err(p): c = co.copy(); c[4, :], c[5, :], c[6, :] = p[0], p[1], p[2]; return ((pd.Series(f(c, near) / S[near], q.index[near]).groupby(g).mean() / den - 1).reindex(use) * np.where([float(u.split(",")[0][1:]) < -2 for u in use], .5, 1.)).to_numpy()
        co[4:7, j] = least_squares(err, np.zeros(3), x_scale=.02).x
    print("after, corrections by expiry:"); print(pd.DataFrame(co[4:7, :len(KNOTS)], ["level", "above", "below"], [f"{k:.0f}d" for k in KNOTS]).round(3).to_string()); print(table(co).to_string()); co[4:7, 0] = co[4:7, 1]; W[s]["pin"] = co[4:7, :len(KNOTS)].tolist()
json.dump(W, open("data/smile_wings.json", "w"))
