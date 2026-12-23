import sys, time, pandas as pd
from optedge.data import chains, market
from optedge.features.surface import surface_features
s = sys.argv[1]; t0 = time.time()
ch = chains.load(s)
f = surface_features(ch, market.bars("close")[s]); f.to_parquet(f"data/surf_{s}.parquet")
print(s, f.shape, f"{time.time()-t0:.0f}s"); print(f[["atm_9","atm_30","atm_60","skew_30","slope_9_30","pc_vol","gex"]].describe().loc[["count","mean","min","max"]].round(3).to_string())
