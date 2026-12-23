"""Bid-ask spread in basis points of the ETF price by year, delta and expiry (quotes only, no returns)."""
import duckdb, pandas as pd
con = duckdb.connect()
for s in ("SPY", "QQQ"):
    q = f"""with px as (select date::date dt, any_value(close) spot from read_parquet('data/bars.parquet') where sym='{s}' group by 1),
    a as (select (date '1970-01-01' + c.d::int) dt, abs(delta) ad, c.e - c.d dte, (ask-bid) sp, (ask+bid)/2 m from read_parquet('data/chain_{s}.parquet') c where bid>0 and c.e - c.d between 5 and 46 and abs(delta) between .05 and .85),
    b as (select year(a.dt) y, a.*, spot from a join px on a.dt=px.dt)
    select y, case when dte<=11 then 'w1' when dte<=20 then 'w2' when dte>=24 then 'm1' end bk, case when ad<.12 then '05-12' when ad<.25 then '12-25' when ad<.4 then '25-40' when ad<.6 then '40-60' else '60-85' end db,
    median(sp/spot)*1e4 bp, median(sp/m)*100 pct, median(sp)*100 cents, count(*) n from b where dte<=20 or dte>=24 group by all"""
    d = con.execute(q).df(); d = d[d.y.isin([2009, 2012, 2015, 2018, 2020, 2021, 2022, 2023, 2024, 2025])]
    for v, nm in (("bp", "bp of ETF price"), ("pct", "% of premium"), ("cents", "cents")):
        print(s, "median full spread,", nm); print(d.pivot_table(index=["bk", "db"], columns="y", values=v).round(1 if v != "bp" else 2).to_string())
