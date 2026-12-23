"""Shared set-up for development-year strategy tests (<= 2022)."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.account import stats
from optedge.strategy import Spec, attach, eligible, fit_exit, paths, simulate
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]
def data(delay=0): return pd.concat([attach(pd.read_parquet(f"data/panel_{s}_synth.parquet").query("date >= '2008-06-01'"), B[B.sym == s].set_index("date").close, cb.vix, cb.vix3m, delay) for s in ("SPY", "QQQ")], ignore_index=True)
D0, D1 = data(0), data(1); dates = B[(B.sym == "SPY") & (B.date >= "2008-06-01")].date.pipe(pd.DatetimeIndex)
def loyo_exit(E):
    ex = np.full(len(E), 5); V, M, X, S = paths(E); y = E.date.dt.year.to_numpy()
    for Y in np.unique(y): te = y == Y; tr = (E.date < pd.Timestamp(Y, 1, 1) - pd.Timedelta(days=14)) | (E.date > pd.Timestamp(Y, 12, 31) + pd.Timedelta(days=14)); ex[te] = fit_exit(E[tr]).exit_day(V[te], M[te], X[te], S[te])
    return ex
def show(tag, D, sp, mdp=True):
    E = eligible(D, sp); ex = loyo_exit(E) if mdp else np.full(len(E), sp.hold); eq, L = simulate(E, dates, sp, ex); y = eq.groupby(eq.index.year).last(); y = y / y.shift().fillna(1) - 1; o = {**tag, "trades/yr": len(L) / (len(dates) / 252), "win%": 100 * (L.r > 0).mean(), "avg r%": 100 * L.r.mean(), **stats(eq), "yrs up": f"{(y > 0).sum()}/{len(y)}", "best": 100 * y.max(), "worst": 100 * y.min()}
    for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022")): o[f"SR {a[2:]}-{b[2:]}"] = stats(eq, a, b)["Sharpe"]
    return o, eq, L
