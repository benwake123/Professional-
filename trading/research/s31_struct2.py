"""Weekend decay, calendars and butterflies: 2008-2022 in three eras, full costs."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import cell as line, load_panel
P = load_panel(); P["dow"] = P.date.dt.dayofweek
P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], ["08-13","14-18"], "19-22")
F = pd.read_parquet("data/feat_etf.parquet")[["m_vix_ts","m_vix_ma10","ma200","rsi2"]]; P = P.join(F, on=["date","sym"])
print("1) Weekend: enter Friday, exit Monday (3 calendar days) vs other days held 1 session; full costs")
rows = []
for st in ("straddle","iron_condor_20_10","iron_fly_50_20","put_credit_30_15"):
    for bk in ("w1","m1"):
        g = P[(P.struct == st) & (P.bucket == bk)]; rows.append((st, bk, *(line(g[(g.dow == 4) & (g.era == e)], 1) for e in ("08-13","14-18","19-22")), *(line(g[(g.dow < 4) & (g.era == e)], 1) for e in ("08-13","14-18","19-22"))))
print(pd.DataFrame(rows, columns=["st","bk","Fri 08-13","Fri 14-18","Fri 19-22","oth 08-13","oth 14-18","oth 19-22"]).to_string(index=False))
print("\n2) Calendars / butterflies, 5-day hold, by regime"); rows = []
reg = {"all": P.dow >= 0, "backwardation": P.m_vix_ts > 0, "vix>1.1": P.m_vix_ma10 > np.log(1.1), "contango & up": (P.m_vix_ts < -.08) & (P.ma200 > 0)}
for st in ("call_calendar_50","put_calendar_50","put_calendar_30","call_diagonal_60_30","put_bwb_40_25_08","put_fly_45_30_18"):
    for bk in ("w1","w2","m1"):
        for nm, m in reg.items():
            g = P[m & (P.struct == st) & (P.bucket == bk)]
            if len(g) > 100: rows.append((st, bk, nm, len(g), *(line(g[g.era == e], 5) for e in ("08-13","14-18","19-22"))))
print(pd.DataFrame(rows, columns=["st","bk","regime","n","08-13","14-18","19-22"]).to_string(index=False))
