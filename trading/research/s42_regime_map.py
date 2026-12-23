"""Which structure pays in which market regime, at today's costs? SPY+QQQ, 5-session hold, 2008-2022, three eras."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel
P = load_panel(["SPY", "QQQ"], "_modern", config.VALID_END); P["r"] = (P.pnl5 / P.maxloss).clip(-1.5, 8)
cb = pd.read_parquet("data/cboe.parquet"); term = np.log(cb.vix / cb.vix3m); 
B = pd.read_parquet("data/bars.parquet"); C = B[(B.date <= config.VALID_END) & B.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="close")
tr = np.log(C / C.rolling(200).mean()).stack().rename("trend"); z = (np.log(C).diff(5) / (np.log(C).diff().rolling(63).std() * np.sqrt(5))).stack().rename("z5")
P = P.join(term.rename("term"), on="date").join(tr, on=["date", "sym"]).join(z, on=["date", "sym"])
P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], ["08-13", "14-18"], "19-22")
P["T"] = np.where(P.trend > 0, "up", "down"); P["V"] = np.select([P.term.isna(), P.term > 0, P.term > -.08], ["n/a", "3 panic", "2 uneasy"], "1 calm"); P["Z"] = np.select([P.z5 < -1, P.z5 > 1], ["dip", "rip"], "mid")
S = [("long_call_35", "w2"), ("long_call_50", "w2"), ("put_credit_30_15", "w2"), ("call_debit_50_25", "w2"), ("long_put_50", "w2"), ("put_debit_50_25", "w2"), ("call_credit_40_20", "w2"), ("iron_condor_20_10", "w1")]
def f(g):
    m = g.groupby("era").r.mean() * 100; d = g.groupby("date").r.mean(); return "/".join(f"{m.get(e, np.nan):+.0f}" for e in ("08-13", "14-18", "19-22")) + f" ({d.mean() / d.std() * np.sqrt(50.4):+.1f})"
P = P[P.V != "n/a"]
for keys in (["T", "V"], ["T", "Z"], ["V", "Z"]):
    rows = {}
    for k, g in P.groupby(keys):
        o = {"days": g.date.nunique()}
        for st, bk in S: h = g[(g.struct == st) & (g.bucket == bk)]; o[f"{st}"] = f(h) if len(h) > 60 else "-"
        rows[" ".join(k)] = o
    print(f"\nmean % return on risk by era 08-13/14-18/19-22 (annualised Sharpe while in regime): {keys}"); print(pd.DataFrame(rows).T.to_string())
