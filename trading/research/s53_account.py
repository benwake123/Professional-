"""Compare full trading policies as real accounts, 2008-2022, today's costs. Engine forecasts are leave-one-year-out."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.account import run, stats
D = pd.read_parquet("data/ev_dev.parquet"); D["sr"] = D.ev / D.esd
for h in range(1, 8): D[f"p{h}"] = D[f"pnl{h}"] / D.maxloss
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); C = B[(B.date <= config.VALID_END) & B.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="close"); l = np.log(C); sd = l.diff().rolling(63).std(); v = cb.vix.reindex(C.index).ffill(); v3 = cb.vix3m.reindex(C.index)
pan = (v > v3) | (v3.isna() & (v / v.rolling(63).mean() > 1.22)); S = {s: pd.Series(np.select([pan, (l[s] > np.log(C[s].rolling(200, min_periods=150).mean())) & (l[s].diff(5) / (sd[s] * np.sqrt(5)) < -1), l[s] > np.log(C[s].rolling(200, min_periods=150).mean())], ["panic", "dip", "up"], "down"), C.index) for s in ("SPY", "QQQ")}
D["state"] = np.where(D.sym == "SPY", S["SPY"].reindex(D.date).to_numpy(), S["QQQ"].reindex(D.date).to_numpy()); dates = C.index[(C.index >= "2008-06-01")]
def pickrows(state, sym, struct, bucket, frac): g = D[(D.state == state) & D.sym.isin(sym) & (D.struct == struct) & (D.bucket == bucket)].copy(); g["frac"] = frac; return g
def policy(parts): return pd.concat([pickrows(*p) for p in parts])
both = ["SPY", "QQQ"]; pol = {
 "always QQQ call35 w2": pd.concat([D[(D.sym == "QQQ") & (D.struct == "long_call_35") & (D.bucket == "w2")].assign(frac=.02)]),
 "states: panic calls + dip spreads": policy([("panic", both, "long_call_35", "w2", .015), ("panic", both, "put_credit_30_15", "w2", .02), ("dip", both, "put_credit_20_10", "w2", .03), ("dip", both, "long_call_50", "w2", .01)]),
 "states + QQQ calls in uptrend": policy([("panic", both, "long_call_35", "w2", .015), ("panic", both, "put_credit_30_15", "w2", .02), ("dip", both, "put_credit_20_10", "w2", .03), ("dip", both, "long_call_50", "w2", .01), ("up", ["QQQ"], "long_call_35", "w2", .01)])}
menu = D[D.struct.isin(["long_call_50", "long_call_35", "put_credit_40_20", "put_credit_30_15", "put_credit_20_10"]) & D.bucket.isin(["w2", "m1"])]
for lo in (.05, .10, .15): g = menu[menu.sr > lo].sort_values("sr").groupby(["date", "sym"]).tail(1).copy(); g["frac"] = (g.kelly * .15).clip(0, .04); pol[f"engine pick, pred SR>{lo}"] = g; g2 = g[g.state != "down"]; pol[f"engine pick >{lo}, no downtrend"] = g2
rows = []
for nm, T in pol.items():
    eq, L = run(T, dates); o = {"policy": nm, "trades/yr": len(L) / (len(dates) / 252), "win%": 100 * (L.r > 0).mean(), "avg%": 100 * L.r.mean(), **stats(eq)}
    for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022")): o[f"SR {a[2:]}-{b[2:]}"] = stats(eq, a, b)["Sharpe"]
    rows.append(o)
q = C.QQQ.reindex(dates); s = C.SPY.reindex(dates)
for nm, x in (("[hold QQQ]", q), ("[hold SPY]", s)):
    o = {"policy": nm, **stats(x)}
    for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022")): o[f"SR {a[2:]}-{b[2:]}"] = stats(x, a, b)["Sharpe"]
    rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False))
