import duckdb
q = lambda s: print(duckdb.connect().execute(s).df().to_string(index=False), "\n")
q("select year(date '1970-01-01' + d) y, count(distinct d) snaps, count(distinct sid) syms, count(*)/count(distinct d) rows_per_snap from 'data/stk_chain.parquet' group by 1 order by 1")
