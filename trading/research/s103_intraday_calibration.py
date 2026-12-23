"""Calibrates option values INSIDE the day on traded prices of listed SPY and QQQ options (22 Sep to 22 Dec 2026).

These months belong to the final test year. They are used here only to measure how an option's day high, day low and opening price relate to
its own close, never to look at what a strategy would have earned.
"""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from numba import njit
from optedge.backtest.fast import _iv, _n, _smile
from optedge.pricing.black_scholes import implied_vol_one
R = pd.read_parquet("data/option_bars_check.parquet"); R = R[(R.iv == "1d") & (R.volume >= 100) & (R.close >= .3)]; R["date"] = pd.DatetimeIndex(R.ts).normalize(); E = pd.read_parquet("data/etf_ohlc.parquet").set_index(["sym", "date"]); X = pd.read_parquet("data/index_long.parquet"); V = X[X.sym == "VIX"].set_index("date")
T, cb, vix, ohlc = lab.tapes(until="2026-12-22", start="2026-01-02"); R["dte"] = (R.exp - R.date).dt.days; R = R[R.dte.between(4, 46)]; J = R.join(E.rename(columns=lambda c: "S" + c), on=["sym", "date"]).join(V[["open", "high", "low", "close"]].rename(columns=lambda c: "V" + c), on="date").dropna(); rows = []
for s in T:
    t = T[s]; j = J[J.sym == s].copy(); i = t.dates.get_indexer(j.date); j["lv"], j["ht"], j["r"], j["gap"], j["gap0"], j["m5"], j["sk"], j["tr"], j["sk0"], j["tr0"] = t.LV[i, 3], t.HT[i, 3], t.r[i], t.GAP[i], t.GAP[i - 1], t.M5[i], t.SK[i], t.TR[i], t.SK[i - 1], t.TR[i - 1]; j["co"] = s; rows.append(j[i >= 0])
J = pd.concat(rows); CO = {s: T[s].co for s in T}


@njit
def bs(S, K, T, r, iv, cp): F = S * np.exp((r - .015) * T); s = iv * np.sqrt(T); d = (np.log(F / K) + .5 * s * s) / s; return np.exp(-r * T) * cp * (F * _n(cp * d) - K * _n(cp * (d - s))), _n(d)


iv0, dl = np.empty(len(J)), np.empty(len(J))
for n, z in enumerate(J.itertuples()): F = z.Sclose * np.exp((z.r - .015) * z.dte / 365); iv0[n] = implied_vol_one(z.close, z.Sclose, z.k, z.dte / 365, z.r, .015, z.cp); dl[n] = bs(z.Sclose, z.k, z.dte / 365, z.r, iv0[n] if np.isfinite(iv0[n]) else .2, z.cp)[1]
J["iv0"], J["ad"] = iv0, np.where(J.cp > 0, dl, 1 - dl); J = J[np.isfinite(J.iv0) & J.iv0.between(.05, 1.5)]; mv = J.Sclose / J.Sopen - 1; print(len(J), "contract-days with real trades; delta range", J.ad.quantile([.05, .5, .95]).round(2).to_dict())


def model(z, S, lnv, ahead):
    """Value with the smile model's response to a new index level, a new VIX and a different remaining time, anchored to the contract's own closing price."""
    co = CO[z.sym]; T0, T1 = z.dte / 365, (z.dte + ahead) / 365; a = _smile(co, z.lv, z.ht, z.gap, z.lv - z.m5, z.sk, z.tr, T0); b = _smile(co, z.lv + lnv, z.ht + lnv, z.gap0, z.lv + lnv - z.m5, z.sk0, z.tr0, T1); m0 = _iv(z.k, z.Sclose * np.exp((z.r - .015) * T0), T0, *a, co); m1 = _iv(z.k, S * np.exp((z.r - .015) * T1), T1, *b, co); return bs(S, z.k, T1, z.r, z.iv0 * m1 / m0, z.cp)[0]


def test(pt, ahead, mix, d):
    out = []
    for z in d.itertuples():
        good = (pt == "best"); S = z.Sopen if pt == "open" else (z.Shigh if (z.cp > 0) == good else z.Slow); vv = z.Vopen if pt == "open" else (z.Vlow if S == z.Shigh else z.Vhigh); real = z.open if pt == "open" else z.high if good else z.low
        out.append(np.log(model(z, S, mix * np.log(vv / z.Vclose), ahead) / real))
    return np.array(out)


C = J[(J.cp > 0) & J.ad.between(.08, .55)]; P = J[(J.cp < 0) & J.ad.between(.03, .5)]; print("\nModel value / real traded price - 1, median % (positive = model too generous to whoever holds the option)")
for nm, d in (("calls 8-20 delta", C[C.ad < .2]), ("calls 20-35 delta", C[C.ad.between(.2, .35)]), ("calls 35-55 delta", C[C.ad > .35]), ("puts 3-15 delta", P[P.ad < .15]), ("puts 15-50 delta", P[P.ad >= .15])):
    d = d.sample(min(len(d), 700), random_state=0); print(f"  {nm} (n {len(d)})")
    for pt, grid in (("open", [(a, 1.) for a in (0., .35, .7, 1.)]), ("best", [(a, m) for a in (0., .35, .5, .7) for m in (0., .5, 1.)]), ("worst", [(a, m) for a in (0., .35, .5) for m in (0., .5, 1.)])): print(f"     {pt:5} " + "  ".join(f"T+{a} vix{int(100 * m)}%: {100 * np.median(test(pt, a, m, d)):+.1f}" for a, m in grid))
