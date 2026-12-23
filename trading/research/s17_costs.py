"""Gross vs net: how much of each structure's P&L goes to costs, by era. No holdout data."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from optedge import config
from optedge.backtest import structures as st
from optedge.backtest.evaluate import summarize
from optedge.data import chains, market
S = ["put_credit_30_15","put_credit_20_10","iron_condor_20_10","straddle","long_call_50","long_put_35","call_credit_30_15"]
def one(s, x, com):
    ch = chains.load(s); p = st.build_panel(ch, market.bars("close")[s], S, ["w1","m1"], cross=x, commission=com, fees=0.05 if com else 0.0)
    p["x"] = {(0,0): "mid, no fees", (.5,0): "half spread, $0 comm", (1,.65): "full spread + $0.65"}[(x, com)]; return p
P = pd.concat(Parallel(6)(delayed(one)(s, x, c) for s in ("SPY","QQQ") for x, c in ((0,0),(.5,0),(1,.65))))
P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], ["08-13","14-18"], "19-22"); P["ret"] = P.pnl5/P.maxloss
P = P[P.ret.notna()]
g = P.groupby(["struct","bucket","x","era"]).ret.mean().mul(100).unstack(["x","era"]).round(1)
print(g[["mid, no fees","half spread, $0 comm","full spread + $0.65"]].to_string())
