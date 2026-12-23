"""Build structure P&L panels. Research window unless a holdout reason is given."""
import sys, time
from optedge.backtest import structures as st
from optedge.data import chains, market
sym, unlock, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None), (sys.argv[3] if len(sys.argv) > 3 else "")
t0 = time.time(); ch = chains.load(sym, unlock); p = st.build_panel(ch, market.bars("close", unlock)[sym])
p.to_parquet(f"data/panel_{sym}{tag}.parquet"); print(sym, len(p), "rows", ch.dates[0].date(), ch.dates[-1].date(), f"{time.time()-t0:.0f}s stale={p.stale.mean():.3f}")
