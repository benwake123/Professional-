"""How at-the-money vol and smile shape really respond to (VIX change, index return). 2008-2022."""
import numpy as np, pandas as pd, statsmodels.api as sm
from optedge.data import chains
from optedge.models.score import market_state
cb = pd.read_parquet("data/cboe.parquet"); res = {}
def at(Zi, T, col):
    ok = np.isfinite(Zi[:, 2]); return np.interp(T, Zi[ok, 0], Zi[ok, col]) if ok.sum() >= 2 else np.nan
for sym in ("SPY", "QQQ"):
    dates = chains.load(sym).dates; Z = np.load(f"data/smile_{sym}.npy"); _, iv0 = market_state(sym, dates); X = pd.read_parquet("data/bars.parquet").query("sym==@sym").set_index("date").close.reindex(dates); v = np.log(cb.vix.reindex(dates).ffill())
    for h, cal in ((3, 4), (5, 7), (7, 10)):
        u = ((X.shift(-h) / X - 1) / (iv0 * np.sqrt(h / 252))).to_numpy(); dv = (v.shift(-h) - v).to_numpy(); n = len(dates)
        for T in (3, 7, 14, 25, 40):
            a0 = np.array([at(Z[i], T / 365, 2) for i in range(n)]); b0 = np.array([at(Z[i], T / 365, 3) for i in range(n)]); c0 = np.array([at(Z[i], T / 365, 4) for i in range(n)])
            y = np.full(n, np.nan); y[:-h] = np.log(a0[h:] / a0[:-h]); yb = np.full(n, np.nan); yb[:-h] = b0[h:] - b0[:-h]; yc = np.full(n, np.nan); yc[:-h] = c0[h:] - c0[:-h]
            m = np.isfinite(y + u + dv) & (np.abs(u) < 5); A = np.column_stack([np.ones(n), dv, u, np.clip(u, 0, None) ** 2]); f = sm.OLS(y[m], A[m]).fit(); f1 = sm.OLS(y[m], A[m][:, :2]).fit()
            g = sm.OLS(yb[m], np.column_stack([np.ones(n), u, b0 - np.nanmean(b0)])[m]).fit(); k = sm.OLS(yc[m], np.column_stack([np.ones(n), u, c0 - np.nanmean(c0)])[m]).fit()
            if h == 5: print(sym, f"h={h} T={T:>2}d  ATM: const {f.params[0]:+.3f} dVIX {f.params[1]:.2f} ret {f.params[2]:+.3f} up^2 {f.params[3]:+.4f}  R2 {f1.rsquared:.2f}->{f.rsquared:.2f} | slope b: const {g.params[0]:+.3f} ret {g.params[1]:+.4f} revert {g.params[2]:+.2f} | curve c: ret {k.params[1]:+.4f} revert {k.params[2]:+.2f} mean {np.nanmean(c0):.3f}")
            res[(sym, h, T)] = [*f.params, *g.params, *k.params, np.nanmean(b0), np.nanmean(c0)]
pd.DataFrame(res, index=["a0", "a_v", "a_u", "a_uu", "b0", "b_u", "b_rev", "c0", "c_u", "c_rev", "bbar", "cbar"]).T.rename_axis(["sym", "h", "T"]).to_csv("optedge/models/vol_response.csv", float_format="%.6f")
