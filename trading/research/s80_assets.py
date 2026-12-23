"""Files the live system needs, so it can run without the 5 GB research data folder:
  optedge/models/library.npz   every market day since 1990: state, and what followed over 1-7 sessions
  optedge/models/spreads.json  typical bid-ask spread by delta and days to expiry (2021-2022)
"""
import json, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.costs import spread_table
from optedge.models.analog import build_library
from optedge.models.engine import binning
L = build_library(until="2026-12-31"); np.savez_compressed("optedge/models/library.npz", dates=L.dates, X=L.X.astype(np.float32), U=L.U.astype(np.float32), V=L.V.astype(np.float32), mu=L.mu, sd=L.sd)
json.dump({s: spread_table(s).round(8).tolist() for s in ("SPY", "QQQ")}, open("optedge/models/spreads.json", "w"))
print("library", L.X.shape, L.dates.min(), L.dates.max()); import os; print({f: os.path.getsize(f"optedge/models/{f}") // 1024 for f in ("library.npz", "spreads.json")}, "KB")
