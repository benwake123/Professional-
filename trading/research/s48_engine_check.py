"""Reality check: feed the engine what actually happened to the index and VIX; does it reproduce the real option P&L 5 sessions later?"""
import time, numba as nb, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.costs import DELTA_EDGES, DTE_EDGES, spread_table
from optedge.backtest.evaluate import load_panel
from optedge.data import chains
from optedge.models.engine import CAL, RESP_T, _interp, _value, moved_smile, response
from optedge.models.score import SLOT, leg_anchor, leg_arrays, market_state
KEEP = ["long_call_50","long_call_35","long_call_25","put_credit_40_20","put_credit_30_15","put_credit_20_10","call_debit_50_25","long_put_50","long_put_35","put_debit_50_25","call_credit_30_15","iron_condor_20_10","straddle"]
cb = pd.read_parquet("data/cboe.parquet")
@nb.njit(parallel=True)
def real(day, slot, k, cp, side, qty, nl, off, entry, ml, spot, Z, sc, u, dv, rt, rc, cal, tab, de, te, fee):
    out = np.full(day.size, np.nan)
    for r in nb.prange(day.size):
        i, s = day[r], slot[r]
        if not np.isfinite(Z[i, s, 2]) or not np.isfinite(u[i] * dv[i] * sc[i]): continue
        xs, ys, m = np.empty(5), np.empty(5), 0
        for q in range(5):
            if np.isfinite(Z[i, q, 2]): xs[m], ys[m] = Z[i, q, 0], Z[i, q, 2]; m += 1
        T1 = max(Z[i, s, 0] - cal / 365., 0.); a, b, c = moved_smile(u[i], dv[i], max(T1, 1 / 365), _interp(T1, xs, ys, m), Z[i, s, 3], Z[i, s, 4], rt, rc)
        out[r] = (entry[r] + _value(Z[i, s, 1] * (1 + u[i] * sc[i]), a, b, c, T1, spot[r], k[r], cp[r], side[r], qty[r], off[r], nl[r], tab, de, te, fee)) / ml[r]
    return out
for sym in ("SPY", "QQQ"):
    t0 = time.time(); P = load_panel([sym], "_modern", config.VALID_END); P = P[P.struct.isin(KEEP)].reset_index(drop=True); Z = np.load(f"data/smile_{sym}.npy"); ch = chains.load(sym); dates = ch.dates; tab = spread_table(sym); h = 5
    _, iv0 = market_state(sym, dates); X = pd.read_parquet("data/bars.parquet").query("sym==@sym").set_index("date").close.reindex(dates); u = ((X.shift(-h) / X - 1) / (iv0 * np.sqrt(h / 252))).to_numpy(); v = np.log(cb.vix.reindex(dates).ffill()); dv = (v.shift(-h) - v).to_numpy()
    k, cp, side, qty, nl = leg_arrays(P); day = dates.get_indexer(P.date); off = leg_anchor(P, ch, Z)
    P["model"] = real(day.astype(np.int64), P.bucket.map(SLOT).to_numpy(np.int64), k, cp, side, qty, nl, off, P.entry.to_numpy(float), P.maxloss.to_numpy(float), P.spot.to_numpy(float), Z, iv0.to_numpy(float) * np.sqrt(h / 252), u, dv, RESP_T, response(sym, h), float(CAL[h]), tab, DELTA_EDGES, DTE_EDGES.astype(float), .0005)
    P["real"] = P.pnl5 / P.maxloss; g = P.dropna(subset=["model", "real"]); g = g[~g.stale]
    q = g.groupby(["struct", "bucket"]).apply(lambda x: pd.Series({"n": len(x), "real mean%": 100 * x.real.mean(), "model mean%": 100 * x.model.mean(), "bias": 100 * (x.model - x.real).mean(), "corr": np.corrcoef(x.real, x.model)[0, 1], "median |err| %": 100 * (x.real - x.model).abs().median()}))
    print(sym, f"{time.time() - t0:.0f}s"); print(q[q.index.get_level_values(1).isin(["w2", "m1"])].round(2).to_string())
