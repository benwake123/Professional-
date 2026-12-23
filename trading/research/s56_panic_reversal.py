"""Nagel (2012): do beaten-down liquid stocks rebound harder in market panics? Survivorship-free prices, 2011-2023 (stock holdout 2024+ untouched)."""
import sys, duckdb, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import nw_t
from optedge.features.regime import classify
src = sys.argv[1]; con = duckdb.connect()
con.execute(f"""create table px as select date::date d, act_symbol s, open::double o, close::double c, volume::double v from read_csv('{src}/ohlcv.csv', header=true, all_varchar=true) where close is not null and close::double > 0 and date <= '2023-12-31'""")
con.execute(f"""create table sp as select act_symbol s, ex_date::date d, product(to_factor::double/for_factor::double) k from read_csv('{src}/split.csv', header=true, all_varchar=true) where to_factor::double>0 and for_factor::double>0 group by all""")
con.execute(f"""create table sy as select act_symbol s, max(is_etf) etf from read_csv('{src}/symbol.csv', header=true, all_varchar=true) group by 1""")
print(con.execute("select count(*) n, count(distinct s) syms, min(d), max(d) from px").df().to_string(index=False))
con.execute("""create table r as select px.d, px.s, px.c, px.c*px.v dv, ln(px.c*coalesce(sp.k,1)/lag(px.c) over w) lr, date_diff('day', lag(px.d) over w, px.d) gap from px left join sp on sp.s=px.s and sp.d=px.d left join sy on sy.s=px.s where coalesce(sy.etf,'0')!='1' window w as (partition by px.s order by px.d)""")
con.execute("""create table f as select *, avg(dv) over (partition by s order by d rows between 62 preceding and 1 preceding) adv, sum(lr) over (partition by s order by d rows between 4 preceding and current row) r5, sum(lr) over (partition by s order by d rows between 1 following and 5 following) f5, sum(lr) over (partition by s order by d rows between 1 following and 3 following) f3,
 stddev(lr) over (partition by s order by d rows between 68 preceding and 6 preceding) sd, count(lr) over (partition by s order by d rows between 68 preceding and 6 preceding) n, max(abs(lr)) over (partition by s order by d rows between 1 following and 5 following) mx, count(lr) over (partition by s order by d rows between 1 following and 5 following) nf from r where gap is null or gap<=7""")
U = con.execute("select * from (select d date, s, c, adv, r5, f5, f3, sd, row_number() over (partition by d order by adv desc) rk from f where n>=50 and adv>0 and c>=5 and nf=5) where rk<=400").df(); U["date"] = pd.to_datetime(U.date); print("liquid universe rows", len(U), "names", U.s.nunique(), "| extreme 5-day moves >60%:", (U.f5.abs() > .6).sum())
U["f5"], U["f3"] = np.expm1(U.f5.clip(-.8, .8)), np.expm1(U.f3.clip(-.8, .8)); g = U.groupby("date"); U["z"] = U.r5 / (U.sd * np.sqrt(5)); U["mz"] = U.z - g.z.transform("mean"); U["q"] = g.mz.rank(pct=True); U["ex"] = U.f5 - g.f5.transform("mean")
cb = pd.read_parquet("data/cboe.parquet"); spy = pd.read_parquet("data/bars.parquet").query("sym=='SPY'").set_index("date").close; R = classify(spy[:"2023-12-31"], cb.vix, cb.vix3m).state; U["state"] = R.reindex(U.date).to_numpy(); eras = [("2011", "2013"), ("2014", "2018"), ("2019", "2021"), ("2022", "2023")]
for nm, col in (("raw next-5-session return", "f5"), ("return minus the average liquid stock", "ex")):
    rows = []
    for st in ("panic", "dip", "up", "down"):
        for lab, m in (("bottom 5%", U.q <= .05), ("bottom 10%", U.q <= .10), ("top 10%", U.q >= .90), ("everyone", U.q > -1)):
            k = U[m & (U.state == st)].groupby("date")[col].mean(); o = {"state": st, "group": lab, "days": len(k)}
            for a, b in eras: z = k[a:b]; o[f"{a[2:]}-{b[2:]}"] = f"{100 * z.mean():+.2f}%" if len(z) > 5 else "-"
            o["all"], o["t"] = 100 * k.mean(), nw_t(k.to_numpy(), 6); rows.append(o)
    print(f"\n{nm}"); print(pd.DataFrame(rows).round(2).to_string(index=False))
U[["date", "s", "c", "adv", "r5", "z", "mz", "q", "f5", "ex", "sd", "state"]].to_parquet("data/stk_reversal.parquet")
