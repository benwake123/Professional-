"""Data-quality profile of the raw ETF option archives."""
import sys
import duckdb

raw = sys.argv[1]
c = duckdb.connect()
for s in ("SPY", "QQQ", "IWM"):
    f = f"{raw}/{s}_options.parquet"
    print(s, c.sql(f"""select count(*) n, min(date)::date d0, max(date)::date d1, count(distinct date) ndays,
        round(avg((bid>0)::int),3) bid_pos, round(avg((ask<bid)::int),5) crossed,
        round(avg((implied_volatility is null)::int),4) iv_null from '{f}'""").df().to_string(index=False))
    print(c.sql(f"""with t as (select *, (expiration::date - date::date) dte from '{f}' where abs(delta) between .15 and .6 and bid>0)
        select year(date) y, count(distinct date) d, round(count(*)*1.0/count(distinct date)) rows_per_day,
        round(median(case when dte between 5 and 16 then (ask-bid)/((ask+bid)/2) end),4) relspr_5_16d,
        round(median(case when dte between 5 and 16 then (ask-bid) end),3) spr_5_16d,
        round(median(case when dte between 25 and 50 then (ask-bid)/((ask+bid)/2) end),4) relspr_25_50d,
        round(count(distinct case when dte between 1 and 16 then expiration end)*1.0/count(distinct date),2) near_exp
        from t group by 1 order by 1""").df().to_string(index=False))
