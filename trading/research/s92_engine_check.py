"""Does the fast engine agree with the earlier rebuilt chains and with real quotes?"""
import time, sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from optedge.backtest.structures import STRUCTURES
t0 = time.time(); T, cb, vix, ohlc = lab.tapes(); print("tapes", f"{time.time() - t0:.1f}s"); 
hw = pd.read_parquet("data/real_eligible.parquet"); old = pd.read_parquet("data/rebuilt_eligible.parquet")
for sym in ("SPY", "QQQ"):
    for k in ("bull_rr_25_30_10", "bull_rr_35_35_10", "put_credit_35_10"):
        t1 = time.time(); V, E, ML, MG, K = T[sym].paths(STRUCTURES[k], 14); r5 = pd.Series(V[:, 4, 3] / ML, T[sym].dates); rows = []
        for nm, D in (("real 2011-22", hw), ("rebuilt 1991-2010", old)):
            d = D[(D.sym == sym) & (D.struct == k)].set_index("date").V5; j = pd.concat([d, r5], axis=1, keys=["a", "b"]).dropna(); rows.append(f"{nm}: n {len(j)} corr {j.a.corr(j.b):.3f} mean {100 * j.a.mean():+.1f} vs {100 * j.b.mean():+.1f}")
        print(sym, k, " | ".join(rows), f"{time.time() - t1:.2f}s")
