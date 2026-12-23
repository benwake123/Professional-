"""Fit smiles, estimate how at-the-money vol at each tenor responds to a VIX move, and test the exit repricing against real quotes."""
import time, numpy as np, pandas as pd
from optedge import config
from optedge.data import chains, market
from optedge.models.smiles import SLOTS, fit_smiles
cb = pd.read_parquet("data/cboe.parquet"); T3 = pd.read_parquet("data/treasury.parquet")["3_month"] / 100
for sym in ("SPY", "QQQ"):
    t0 = time.time(); ch = chains.load(sym); rate = T3.reindex(ch.dates, method="ffill").fillna(0).to_numpy(); Z = fit_smiles(ch, rate); np.save(f"data/smile_{sym}.npy", Z)
    spot = pd.read_parquet("data/bars.parquet").query("sym==@sym").set_index("date").close.reindex(ch.dates)
    print(sym, f"{time.time() - t0:.1f}s", "days fitted by slot", np.isfinite(Z[:, :, 1]).sum(0), "median rmse (vol pts)", (100 * np.nanmedian(Z[:, :, 5], 0)).round(2), "median |F/S-1| bp", (1e4 * np.nanmedian(np.abs(Z[:, :, 1] / spot.to_numpy()[:, None] - 1), 0)).round(1))
    print("   median shape b", np.nanmedian(Z[:, :, 3], 0).round(3), "c", np.nanmedian(Z[:, :, 4], 0).round(3))
    v = np.log(cb.vix.reindex(ch.dates).ffill().to_numpy()); w = np.sqrt(Z[:, :, 0]); atm2 = Z[:, :, 2]
    # constant-tenor at-the-money vol by interpolating total variance, then elasticity to VIX over 5 sessions
    ten = np.array([4, 7, 14, 30]) / 365; CT = np.full((len(v), 4), np.nan)
    for i in range(len(v)):
        ok = np.isfinite(atm2[i]);
        if ok.sum() >= 2: CT[i] = np.sqrt(np.interp(ten, Z[i, ok, 0], atm2[i, ok] ** 2))
    for h in (3, 5):
        dv = v[h:] - v[:-h]; out = []
        for j in range(4):
            y = np.log(CT[h:, j] / CT[:-h, j]); m = np.isfinite(y) & np.isfinite(dv); b = np.polyfit(dv[m], y[m], 1); out.append((round(b[0], 2), round(np.corrcoef(dv[m], y[m])[0, 1], 2)))
        print(f"   h={h}: elasticity to VIX at 4/7/14/30 days (slope, corr):", out)
