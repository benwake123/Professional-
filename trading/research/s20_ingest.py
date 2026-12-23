import sys, time, pandas as pd
from optedge.data import stock_chains as sc
t0 = time.time()
sess = pd.DatetimeIndex(sorted(pd.read_parquet("data/bars.parquet").query("sym=='SPY'").date.unique()))
sc.ingest(sys.argv[1], sess); print(f"ingested in {time.time()-t0:.0f}s")
import duckdb
q = lambda s: print(duckdb.connect().execute(s).df().to_string(index=False), "\n")
q("select count(*) n, count(distinct d) days, count(distinct sid) syms, min(date '1970-01-01' + d) a, max(date '1970-01-01' + d) b from 'data/stk_chain.parquet'")
q("select year(date '1970-01-01' + d) y, count(distinct d) snapshots, count(distinct sid) syms, count(*)/count(distinct d) rows_per_snap from 'data/stk_chain.parquet' group by 1 order by 1")
