"""Structure P&L re-priced at today's spreads and $0.05/contract fees (commission-free broker). 2008-2022 only."""
import sys, time, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.costs import DELTA_EDGES, DTE_EDGES, modernize, spread_table
from optedge.backtest.structures import STRUCTURES, build_panel
from optedge.data import chains
sym = sys.argv[1]; t0 = time.time()
ch = chains.load(sym); b = pd.read_parquet("data/bars.parquet"); spot = b[b.sym == sym].set_index("date").close
assert ch.dates.max() <= pd.Timestamp(config.VALID_END), ch.dates.max()
T = spread_table(sym); print(sym, "full spread, bp"); print(pd.DataFrame(T * 1e4, index=[f"{a:.2f}" for a in DELTA_EDGES[:-1]], columns=[f"<={d}d" for d in DTE_EDGES[1:]]).round(2).to_string())
modernize(ch, spot, T)
P = build_panel(ch, spot, structures=[s for s in STRUCTURES if "calendar" not in s and "fly_45" not in s and "bwb" not in s], buckets=("w1", "w2", "m1"), cross=1.0, commission=0.0, fees=.05)
P.to_parquet(f"data/panel_{sym}_modern.parquet"); print(sym, len(P), P.date.min().date(), P.date.max().date(), f"{time.time() - t0:.0f}s")
