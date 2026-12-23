"""Walk-forward (past data only) version of the state policy, plus fixed-size variants. No minimum-size artefact. Trades from 2012."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.account import run, stats
from optedge.features.regime import FRESH_MAX, classify
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; R, parts = {}, []
cols = ["date", "sym", "struct", "bucket", "maxloss", "spot"] + [f"pnl{h}" for h in range(1, 8)]
for sym in ("SPY", "QQQ"):
    R[sym] = classify(B[B.sym == sym].set_index("date").close, cb.vix, cb.vix3m, FRESH_MAX); parts += [pd.read_parquet(f"data/panel_{sym}_synth.parquet", columns=cols), pd.read_parquet(f"data/panel_{sym}_modern.parquet", columns=cols).query("struct in ['put_credit_30_15','put_credit_20_10','long_call_25']")]
P = pd.concat(parts, ignore_index=True); P = P[P.date >= "2008-06-01"].reset_index(drop=True); P["id"] = P.struct + " " + P.bucket
for h in range(1, 8): P[f"p{h}"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8)
for s in ("SPY", "QQQ"): m = P.sym == s; P.loc[m, "state"] = R[s].state.reindex(P.date[m]).to_numpy(); P.loc[m, "state1"] = R[s].state.shift(1).reindex(P.date[m]).to_numpy()
MENU = {"panic": ["bull_rr_25_30_10 w2", "bull_rr_35_35_10 w2", "bull_synth_50_15 w2", "long_call_35 w2", "put_credit_30_15 w2"], "dip": ["put_credit_20_10 w2", "put_credit_30_15 w2", "put_credit_35_10 w2", "put_credit_35_10 m1", "bull_rr_25_30_10 w2"], "up": ["long_call_35 w2", "bull_rr_35_35_10 w2", "bull_rr_25_30_10 w2", "put_credit_35_10 w2", "long_call_35 m2"], "down": ["bull_rr_25_30_10 w2", "long_call_35 w2"], "stale": ["bull_rr_25_30_10 w2", "long_call_35 w2", "put_credit_35_10 w2"]}
dates = R["SPY"].index[(R["SPY"].index >= "2012-01-01")]; G = {k: v for k, v in P.groupby(["sym", "id"])}
def wf(budget, st_col="state", h=5, first=2012):                   # structure = best past Sharpe in that state; risk scaled so each trade has the same expected volatility x budget
    rows, picks = [], []
    for Y in range(first, 2023):
        for st, b in budget.items():
            for s in ("SPY", "QQQ"):
                best = (-9, None, 1)
                for i in MENU[st]:
                    g = G[(s, i)]; a = pd.concat([G[(q, i)][(G[(q, i)].date < f"{Y - 1}-12-20") & (G[(q, i)][st_col] == st)][f"p{h}"] for q in ("SPY", "QQQ")]).dropna()
                    if len(a) > 40 and a.mean() / a.std() > best[0]: best = (a.mean() / a.std(), i, a.std())
                if best[1] is None: continue
                g = G[(s, best[1])]; t = g[(g.date.dt.year == Y) & (g[st_col] == st)].copy(); t["frac"] = b / best[2] / (h * 2); rows.append(t); picks.append((Y, st, s, best[1]))
    return pd.concat(rows), pd.DataFrame(picks, columns=["Y", "state", "sym", "pick"])
def row(tag, eq, L):
    o = {**tag, "trades/yr": len(L) / (len(eq) / 252), "win%": 100 * (L.r > 0).mean(), **stats(eq)}
    for a, b in (("2012", "2015"), ("2016", "2019"), ("2020", "2022")): o[f"SR {a[2:]}-{b[2:]}"] = stats(eq, a, b)["Sharpe"]
    return o
out = []; S = {"fresh panic": {"panic": .15}, "fresh dip": {"dip": .15}, "fresh stress (both)": {"panic": .15, "dip": .15}, "stale stress": {"stale": .10}, "up only": {"up": .05}, "fresh stress + up": {"panic": .15, "dip": .15, "up": .05}, "fresh stress + up, more base": {"panic": .15, "dip": .15, "up": .08}}
for nm, b in S.items():
    for col, tag in (("state", "same close"), ("state1", "next day")):
        T, K = wf(b, col); eq, L = run(T, dates, hold=5, cap_total=.8, cap_day=.4); out.append(row({"walk-forward policy": nm, "entry": tag}, eq, L))
        if nm == "fresh stress + up" and col == "state": keep = K
print(pd.DataFrame(out).round(2).to_string(index=False)); x = B[B.date.isin(dates)].pivot(index="date", columns="sym", values="close")
for s in ("SPY", "QQQ"): print(f"hold {s}:", {k: round(v, 2) for k, v in stats(x[s]).items()}, [round(stats(x[s], a, b)["Sharpe"], 2) for a, b in (("2012", "2015"), ("2016", "2019"), ("2020", "2022"))])
print(keep.groupby(["state", "sym"]).pick.apply(lambda x: x.value_counts().to_dict()).to_string())
