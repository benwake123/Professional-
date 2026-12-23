"""THE locked test. Frozen spec, 2023 onwards, run once. Every number printed here goes into the report unchanged."""
import json, sys, numpy as np, pandas as pd, statsmodels.api as sm
from optedge import config
from optedge.backtest.account import stats
from optedge.backtest.costs import modernize, spread_table
from optedge.backtest.structures import build_panel
from optedge.data import chains
from optedge.strategy import Spec, attach, eligible, fit_exit, paths, simulate
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.HOLDOUT_END]; NEED = ["bull_rr_25_30_10", "bull_rr_35_35_10", "put_credit_35_10"]
dev = pd.concat([attach(pd.read_parquet(f"data/panel_{s}_synth.parquet").query("date >= '2008-06-01'"), B[(B.sym == s) & (B.date <= config.VALID_END)].set_index("date").close, cb.vix, cb.vix3m) for s in ("SPY", "QQQ")], ignore_index=True); M = fit_exit(eligible(dev, Spec())); json.dump({str(k): list(map(float, v)) for k, v in M.coef.items()}, open("optedge/mdp/exit_coef.json", "w"), indent=1)
def panel(s, cost):
    ch = chains.load(s, unlock="final frozen test 2023-2025", since="2022-12-20"); spot = B[B.sym == s].set_index("date").close
    if cost == "model": modernize(ch, spot, spread_table(s))
    return build_panel(ch, spot, structures=NEED, buckets=("w2",), cross=1.0, commission=.65 if cost == "quotes+0.65" else 0.0, fees=.05)
def go(cost="model", delay=0, syms=("SPY", "QQQ"), risk=.04, size=None):
    D = pd.concat([attach(panel(s, cost), B[B.sym == s].set_index("date").close, cb.vix, cb.vix3m, delay) for s in syms], ignore_index=True); D = D[D.date >= "2023-01-01"]; sp = Spec(risk=risk, cap_total=12 * risk, syms=syms, **({"size": size} if size else {})); E = eligible(D, sp); dates = pd.DatetimeIndex(B[(B.sym == "SPY") & (B.date >= "2023-01-01") & (B.date <= D.date.max() + pd.Timedelta(days=10))].date); eq, L = simulate(E, dates, sp, M.exit_day(*paths(E))); return eq, L, E
if __name__ == "__main__":
    rows = []; res = {}
    for nm, kw in {"PRIMARY: 4% risk, cost model": {}, "quotes as recorded": {"cost": "quotes"}, "quotes as recorded + $0.65": {"cost": "quotes+0.65"}, "next-day entry": {"delay": 1}, "IWM only": {"syms": ("IWM",)}, "8% risk": {"risk": .08}, "stress trades only": {"size": {"panic": 1., "dip": 1., "stale": .5, "up": 0.}}}.items():
        eq, L, E = go(**kw); res[nm] = (eq, L); y = eq.groupby(eq.index.year).last(); y = 100 * (y / y.shift().fillna(1) - 1); rows.append({"test": nm, "trades": len(L), "win%": 100 * (L.r > 0).mean(), "avg r%": 100 * L.r.mean(), **stats(eq), **{str(k): v for k, v in y.items()}})
    eq, L = res["PRIMARY: 4% risk, cost model"]; C = B[B.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="adj").reindex(eq.index)
    for s in ("SPY", "QQQ"): y = C[s].groupby(C.index.year).last(); y0 = B[(B.sym == s) & (B.date <= "2022-12-31")].adj.iloc[-1]; y = 100 * (y / y.shift().fillna(y0) - 1); rows.append({"test": f"hold {s} (with dividends)", **stats(C[s]), **{str(k): v for k, v in y.items()}})
    print(f"period {eq.index[0].date()} to {eq.index[-1].date()}"); print(pd.DataFrame(rows).round(2).to_string(index=False)); print("\nby state:"); print(L.groupby("state").r.agg(["size", "mean", "std", "min", "max"]).round(3).to_string())
    r = eq.pct_change().dropna(); X = C.pct_change().loc[r.index]; f = sm.OLS(r, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10}); print(f"\nalpha {252 * 100 * f.params['const']:+.1f}%/yr (t {f.tvalues['const']:.2f}), beta SPY {f.params['SPY']:.2f}, QQQ {f.params['QQQ']:.2f}, R2 {f.rsquared:.2f}")
    eq.to_frame("equity").to_parquet("data/holdout_equity.parquet"); L.to_parquet("data/holdout_trades.parquet")
