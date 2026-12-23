"""Is the intraday part of the engine fair? Rebuild each option trade hour by hour from hourly SPY, QQQ and VIX prices (2025, a year already used)
and compare the best and worst hourly value of the day with the daily short-cut (index high with a lower VIX, index low with the highest VIX)."""
import sys, numpy as np, pandas as pd, yfinance as yf
from pathlib import Path
sys.path.insert(0, "research"); import lab
from optedge.backtest.fast import _leg, _smile
from optedge.backtest.costs import DELTA_EDGES, DTE_EDGES
f = Path("data/hourly_2025.parquet")
if not f.exists():
    out = []
    for s in ("SPY", "QQQ", "^VIX"):
        d = yf.Ticker(s).history(start="2025-01-02", end="2025-12-20", interval="1h", auto_adjust=False)[["Open", "High", "Low", "Close"]]; d.index = pd.DatetimeIndex(d.index).tz_convert("America/New_York").tz_localize(None); d.columns = ["open", "high", "low", "close"]; d["sym"] = s; out.append(d)
    pd.concat(out).rename_axis("ts").reset_index().to_parquet(f)
Hh = pd.read_parquet(f); print(Hh.groupby("sym").ts.agg(["min", "max", "count"])); T, cb, vix, ohlc = lab.tapes(until="2025-12-19"); te = DTE_EDGES.astype(float); C, P = 1, -1
S = {"pcs_10_3": [(-1, P, .10, 1), (1, P, .03, 1)], "pcs_25_10": [(-1, P, .25, 1), (1, P, .10, 1)], "pcs_35_10": [(-1, P, .35, 1), (1, P, .10, 1)], "call_50": [(1, C, .5, 1)], "ic_20_7": [(-1, P, .2, 1), (1, P, .07, 1), (-1, C, .2, 1), (1, C, .07, 1)]}
for sym in ("SPY", "QQQ"):
    h = Hh[Hh.sym == sym].set_index("ts"); v = Hh[Hh.sym == "^VIX"].set_index("ts").close; v = v.reindex(h.index, method="ffill"); t = T[sym]; D = t.dates; day = h.index.normalize(); k = pd.Series(t.P[:, 3], D); scale = (k / h.close.groupby(day).last()).reindex(day).to_numpy(); hp = {c: h[c].to_numpy() * scale for c in ("open", "high", "low", "close")}
    vc = cb.vix.reindex(D); lvv = pd.Series(t.LV[:, 3], D); htt = pd.Series(t.HT[:, 3], D); dlv = np.log(v.to_numpy() / vc.reindex(day).to_numpy()); byday = {d: np.flatnonzero(day == d) for d in np.unique(day)}
    for name, legs in S.items():
        dte = 7 if name != "call_50" else 21; V, E, ML, MG, KK = t.paths(legs, dte); e = t.expiry(dte); dn = (D.to_numpy().astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int); rows = []
        for i in np.flatnonzero((D >= "2025-01-03") & (D <= "2025-12-10")):
            for q in range(1, 4):
                j = i + q
                if j >= len(D) or D[j] not in byday or e[i] - dn[j] <= 0: continue
                vals = []
                for z, m in enumerate(byday[D[j]]):
                    Tj = (e[i] - dn[j] + 1 - (z + 1) / len(byday[D[j]])) / 365
                    lv = lvv.iloc[j] + dlv[m]; a, b, c = _smile(t.co, lv, htt.iloc[j] + dlv[m], t.GAP[j - 1], lv - t.M5[j], t.SK[j - 1], t.TR[j - 1], Tj); vals.append(E[i] + sum(s * qn * (lambda z: z[0] - s * z[1])(_leg(hp["close"][m], KK[i, l], Tj, t.r[j], a, b, c, t.co, r, t.sp, DELTA_EDGES, te)) for l, (s, r, _, qn) in enumerate(legs)))
                u = E[i] if E[i] > 0 else -E[i]; rows.append((max(vals) / u, V[i, q - 1, 1:3].max() / u, min(vals) / u, V[i, q - 1, 1:3].min() / u, vals[-1] / u, V[i, q - 1, 3] / u))
        r = np.array(rows); r = r[np.isfinite(r).all(1)]; print(f"{sym} {name:10} n {len(r)}  best of day: hourly closes {r[:, 0].mean():+.3f} vs short-cut {r[:, 1].mean():+.3f}  (days the target 0.5 is reached {100 * (r[:, 0] >= .5).mean():.0f}% vs {100 * (r[:, 1] >= .5).mean():.0f}%)   worst: {r[:, 2].mean():+.3f} vs {r[:, 3].mean():+.3f} (stop -1 hit {100 * (r[:, 2] <= -1).mean():.0f}% vs {100 * (r[:, 3] <= -1).mean():.0f}%)   last hour {r[:, 4].mean():+.3f} vs close {r[:, 5].mean():+.3f}")
