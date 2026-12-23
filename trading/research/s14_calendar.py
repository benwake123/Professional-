"""Calendar-flow effects: discover on pre-2008 index data, confirm on 2008-2018, then on options."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import summarize
L = pd.read_parquet("data/index_long.parquet")
def cal(ix):
    ix = pd.DatetimeIndex(ix); s = pd.Series(range(len(ix)), index=ix); ym = ix.year*100+ix.month
    tdom = s.groupby(ym).cumcount()+1; tleft = s.groupby(ym).cumcount(ascending=False)       # tleft=0 on last trading day
    first = ix.to_period("M").to_timestamp(); tf = first + pd.to_timedelta((4-first.weekday)%7+14, "D")
    return pd.DataFrame({"tdom": tdom.values, "tleft": tleft.values, "to_opex": (tf-ix).days, "dow": ix.dayofweek}, index=ix)
SIG = {"TOM enter T-4 close": lambda c: c.tleft == 3, "TOM enter T-3 close": lambda c: c.tleft == 2, "TOM enter T-2 close": lambda c: c.tleft == 1, "TOM enter T-1(last) close": lambda c: c.tleft == 0, "TOM enter T+1": lambda c: c.tdom == 1,
  "mid-month T+8": lambda c: c.tdom == 8, "mid-month T+12": lambda c: c.tdom == 12, "opex wk: enter Fri before": lambda c: c.to_opex == 7, "after opex: enter opex Fri": lambda c: c.to_opex == 0,
  "enter Mon": lambda c: c.dow == 0, "enter Tue": lambda c: c.dow == 1, "enter Wed": lambda c: c.dow == 2, "enter Thu": lambda c: c.dow == 3, "enter Fri": lambda c: c.dow == 4}
rows = []
for s in ("SPX","NDX","RUT"):
    d = L[L.sym == s].set_index("date").sort_index(); d = d[~d.index.duplicated()]; c = cal(d.index)
    for H in (3, 5):
        fw = (d.close.shift(-H)/d.close-1)*100
        for nm, f in SIG.items():
            for lab, a, b in (("50-85","1950-01-01","1985-12-31"),("86-07","1986-01-01","2007-12-31"),("08-18","2008-01-01","2018-12-31")):
                w = (d.index >= a) & (d.index <= b) & fw.notna()
                if w.sum() < 300: continue
                x = fw[w & f(c)]; ex = x.mean()-fw[w].mean(); rows.append((nm, s, H, lab, ex, ex/(x.std()/np.sqrt(len(x)))))
R = pd.DataFrame(rows, columns=["sig","idx","H","era","ex","t"])
R["v"] = R.ex.map("{:+.2f}".format)+" ("+R.t.map("{:.1f}".format)+")"
print("excess % over average window (t)"); print(R[R.H == 5].pivot(index="sig", columns=["idx","era"], values="v").reindex(SIG).to_string()); print("\n3-day hold, SPX"); print(R[(R.H == 3) & (R.idx == "SPX")].pivot(index="sig", columns="era", values="v").reindex(SIG).to_string())
P = pd.concat([pd.read_parquet(f"data/panel_{s}.parquet") for s in config.ETFS]); P = P[P.date <= config.TRAIN_END]
allc = cal(L[L.sym == "SPX"].set_index("date").sort_index().index.unique()); P = P.join(allc, on="date")
print("\nOptions 2008-2018, full spread paid: mean % (t)"); out = []
for nm in ("TOM enter T-4 close","TOM enter T-3 close","TOM enter T-2 close","TOM enter T-1(last) close","opex wk: enter Fri before","after opex: enter opex Fri","mid-month T+12"):
    q = P[SIG[nm](P)]; row = {"entry": nm}
    for st, bk in (("long_call_50","w2"),("long_call_50","m1"),("put_credit_40_20","w1"),("long_put_50","w2"),("straddle","m1")):
        g = q[(q.struct == st) & (q.bucket == bk)]; r = (g.pnl5/g.maxloss).dropna(); k = summarize(r, g.loc[r.index,"date"]); row[f"{st}/{bk}"] = f"{100*k['mean']:+.1f} ({k['t']:.1f}) n{k['days']}"
    out.append(row)
print(pd.DataFrame(out).to_string(index=False))
