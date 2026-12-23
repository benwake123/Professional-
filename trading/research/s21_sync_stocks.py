"""When are stock snapshots taken? Compare parity-implied spot with same-day and previous-day closes."""
import numpy as np, pandas as pd, duckdb
from optedge.data import stock_chains as sc
B = pd.read_parquet("data/stk_bars.parquet"); sy = sc.symbols()
c = B.pivot(index="date", columns="sym", values="close")
q = duckdb.connect().execute("""with x as (select d, sid, e, k, max(case when cp=1 then (bid+ask)/2 end) c, max(case when cp=-1 then (bid+ask)/2 end) p,
      max(case when cp=1 then delta end) dl, max(ask-bid) sp from 'data/stk_chain.parquet' where bid>0 and e-d<=20 and d <= date_diff('day', date '1970-01-01', date '2023-12-31') group by 1,2,3,4)
      select d, sid, median(k+c-p) s, count(*) n from x where c is not null and p is not null and dl between .35 and .65 and sp/((c+p)/2)<.1 group by 1,2""").df()
q["date"] = pd.Timestamp("1970-01-01") + pd.to_timedelta(q.d, "D"); q["sym"] = q.sid.map(sy); q = q[q.sym.isin(c.columns)]
L = {k: c.shift(k).stack().rename(f"c{k}") for k in (-1, 0, 1)}
q = q.set_index(["date","sym"]).join(L.values(), how="inner")
for k in (-1, 0, 1): q[f"e{k}"] = (q.s/q[f"c{k}"]-1).abs()*1e4
y = q.index.get_level_values(0).year
print("median |parity spot / close - 1| in bp, versus close on day t+1, t, t-1"); print(q.groupby(y)[["e-1","e0","e1"]].median().round(1).assign(n=q.groupby(y).size()).to_string())
m = (q.e0 > 150); print("share off by >1.5%:", round(m.mean(), 4), "| of those, closer to previous close:", round((q.e1 < q.e0)[m].mean(), 2))
g = (q.s/q.c0-1); nx = (q["c-1"]/q.c0-1); ok = g.abs() < .01; print("corr(gap, next-day return):", round(g[ok].corr(nx[ok]), 3))
