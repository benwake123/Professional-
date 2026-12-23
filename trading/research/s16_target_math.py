"""What must be true for 100% a year? Growth and drawdown by Sharpe ratio and bet size (simulated)."""
import numpy as np, pandas as pd
from optedge.pricing import montecarlo as mc
rows = []
rng = np.random.default_rng(0)
for sr in (.5, .75, 1.0, 1.25, 1.5, 2.0, 2.5):
    row = {"Sharpe": sr, "max possible CAGR (full Kelly)": f"{np.exp(sr**2/2)-1:.0%}"}
    for lab, k in (("full Kelly", 1.0), ("half Kelly", .5)):
        vol = sr * k; R = rng.normal(sr*vol/252, vol/252**.5, size=(20000, 252)); w, dd = mc.path_stats(R)
        row[f"{lab}: median yr"] = f"{np.median(w)-1:.0%}"; row[f"{lab}: P(+100%)"] = f"{(w >= 2).mean():.0%}"; row[f"{lab}: P(DD>50%)"] = f"{(dd < -.5).mean():.0%}"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print("\nSharpe needed for 100% CAGR: full Kelly", round((2*np.log(2))**.5, 2), "| half Kelly", round((2*np.log(2)/.75)**.5, 2))
