import duckdb, pandas as pd, yfinance as yf
c = duckdb.connect()
want = "VXX,UVXY,VIXY,SVXY,SVIX,UVIX,TQQQ,SQQQ,SOXL,SOXS,TNA,TZA,SPXL,SPXS,UPRO,SPXU,SPY,QQQ,IWM,DIA,GLD,SLV,TLT,USO,UNG,XLE,XLF,XLK,XLV,XLI,XLY,XLP,XLU,XLB,XLRE,SMH,XBI,EEM,FXI,EFA,HYG,LQD,ARKK,GDX,KRE,JNUG,NUGT,LABU,BITO,IBIT,MSTR,COIN,TSLA,NVDA".split(",")
q = c.execute(f"""select s.act_symbol sym, count(distinct d) snaps, min(date '1970-01-01'+d) a, max(date '1970-01-01'+d) b, median(case when abs(delta) between .35 and .65 and bid>0 and e-d between 9 and 50 then (ask-bid)/((ask+bid)/2) end) atm_spread, median(case when abs(delta) between .35 and .65 then iv end) iv
  from 'data/stk_chain.parquet' t join 'data/stk_syms.parquet' s using(sid) where s.act_symbol in ({','.join("'"+w+"'" for w in want)}) group by 1 order by 1""").df()
print(q.round(3).to_string(index=False)); print("absent:", sorted(set(want)-set(q.sym)))
d = yf.download(["VIXY","VXX","UVXY","SVXY","^VIX3M","^VIX"], start="2010-01-01", auto_adjust=False, progress=False)["Adj Close"]; print(d.apply(lambda x: (x.first_valid_index().date(), len(x.dropna()))).T.to_string()); d.to_parquet("data/vix_etp.parquet")
