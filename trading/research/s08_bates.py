"""Fit Bates to every research-window day, in parallel chunks (each chunk warm-starts forward only)."""
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from optedge.data import chains, market
from optedge.pricing import surface_fit as sf

def work(sym, a, b):
    import numba; numba.set_num_threads(1)
    ch = chains.load(sym); spot = market.bars("close")[sym]; rf = market.rates(ch.dates)
    return sym, sf.fit_history(ch, spot, rf, range(a, b))

t0 = time.time(); jobs = []
for s in sys.argv[1:]:
    n = chains.load(s).days.size
    cut = np.linspace(0, n, max(n // 130, 2)).astype(int)
    jobs += [(s, a, b) for a, b in zip(cut[:-1], cut[1:])]
R = Parallel(n_jobs=12, batch_size=1)(delayed(work)(*j) for j in jobs)
for s in sys.argv[1:]:
    d = pd.concat([r for k, r in R if k == s]).sort_index(); d.to_parquet(f"data/bates_{s}.parquet")
    print(s, len(d), "days, median IV error", round(d.rmse.median() * 100, 2), "vol pts; p90", round(d.rmse.quantile(.9) * 100, 2), f"| {time.time()-t0:.0f}s", flush=True)
    print(d.median().round(3).to_dict(), flush=True)
