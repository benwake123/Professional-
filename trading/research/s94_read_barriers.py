import pandas as pd, numpy as np
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
D = pd.read_parquet("data/barriers.parquet"); show = ["struct","dte","tp","sl","tmax","hmin","eod","n","win%","avg%","avgwin%","avgloss%","held","SR","e91","e01","e11","e17"]
for z in (1, 0):
    print("\n################", "decisions at the close only" if z else "resting target and stop inside the day")
    for q in ("fresh", "up", "stale", "down"):
        d = D[(D.state == q) & (D.eod == z) & (D.worst > 0) & (D.held >= 1.5)]; print(f"\n=== {q}: {len(d)} cells positive in every era ({100 * len(d) / max(1, ((D.state == q) & (D.eod == z)).sum()):.0f}%). Best by Sharpe"); print(d.sort_values("SR", ascending=False).drop_duplicates(["struct","dte"]).head(9)[show].round(1).to_string(index=False))
