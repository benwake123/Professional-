"""The years the option archive cannot show: 1990 to 2010, with the crashes of 2000-2002 and 2008.

Quotes before 2011 are too sparse to trade (three trades in 2008-09), so the backtest skipped the 2008 crash and its worst
fall looks better than it should. Here the missing chains are rebuilt: a smile model fitted to the real SPY and QQQ surfaces of
2011-2022 turns each day's index level and VIX (VXN for the Nasdaq) into option quotes with today's spreads, and the frozen
strategy trades them. The method is checked first on 2011-2022, where real quotes exist. Nothing is tuned here.
"""
import json, duckdb, numpy as np, pandas as pd
import yfinance as yf
from optedge import config
from optedge.backtest.account import stats
from optedge.backtest.costs import modernize, spread_table
from optedge.backtest.structures import build_panel
from optedge.data.chains import EPOCH, Chain, key
from optedge.mdp.exit_policy import ExitMDP
from optedge.pricing.black_scholes import greeks, price
from optedge.strategy import Spec, attach, eligible, paths, simulate

KINDS = ["bull_rr_25_30_10", "bull_rr_35_35_10", "put_credit_35_10"]; SPEC = Spec(risk=.04, cap_total=.48)
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]
EX = ExitMDP(); EX.coef = {int(h): np.array(b) for h, b in json.load(open("optedge/mdp/exit_coef.json")).items()}
idx = {k: X[X.sym == k].set_index("date").close.sort_index() for k in ("SPX", "NDX")}; etf = {s: B[B.sym == s].set_index("date").close.sort_index() for s in ("SPY", "QQQ")}
f = config.DATA / "vxn.parquet"
if not f.exists(): v = yf.Ticker("^VXN").history(start="2001-01-01", auto_adjust=False).Close; v.index = pd.DatetimeIndex(v.index).tz_localize(None).normalize(); v.to_frame("vxn").to_parquet(f)
vix = cb.vix.dropna(); vxn = pd.read_parquet(f).vxn[:config.VALID_END]; vxn = vxn[(vxn > 5) & (vxn < 150)]
# before 2001 there is no VXN: use its relation to the realised-volatility ratio of the two indices
rr = np.log((np.log(idx["NDX"]).diff().rolling(63).std() / np.log(idx["SPX"]).diff().rolling(63).std().reindex(idx["NDX"].index))); q = pd.concat([np.log(vxn / vix), rr], axis=1, keys=["y", "x"]).dropna(); b = np.polyfit(q.x, q.y, 1); fill = np.exp(b[1] + b[0] * rr) * vix.reindex(rr.index); vxn = vxn.reindex(idx["NDX"].index).fillna(fill); print(f"VXN/VIX = exp({b[1]:.2f} + {b[0]:.2f} log ratio), correlation {np.corrcoef(q.x, q.y)[0, 1]:.2f}")
RATE = np.log1p(pd.read_parquet("data/treasury.parquet")["3_month"].astype(float) / 100)
level = {"SPY": np.log(vix), "QQQ": np.log(vxn.dropna())}; heat = np.log(vix / vix.rolling(63).mean())


def features(lv, ht, T):
    t = np.log(T * 365 / 14); return np.column_stack([np.ones(len(t)), lv, ht, t, ht * t, (lv - 3) * t, ht * ht])


def fit(sym):
    """ATM volatility, skew and curvature as smooth functions of the volatility index, its recent rise and time to expiry."""
    days = duckdb.sql(f"select distinct d from 'data/chain_{sym}.parquet' where d <= {(np.datetime64(config.VALID_END) - EPOCH).astype(int)} order by d").fetchnumpy()["d"]; Z = np.load(f"data/smile_{sym}.npy"); D = pd.DatetimeIndex(EPOCH + days.astype("timedelta64[D]")); assert len(D) == len(Z)
    z = pd.concat([pd.DataFrame(Z[:, s, :5], index=D, columns=["T", "F", "atm", "b", "c"]) for s in range(4)]); z["lv"], z["ht"] = level[sym].reindex(z.index), heat.reindex(z.index); z = z[z.index >= "2011-01-01"].dropna(); z = z[(z.atm > .03) & (z["T"] >= 2 / 365) & (z.b.abs() < 1) & (z.c.abs() < 1)]
    A = features(z.lv.to_numpy(), z.ht.to_numpy(), z["T"].to_numpy()); C = {}
    for k, y in (("atm", np.log(z.atm)), ("b", z.b), ("c", z.c)):
        C[k] = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ C[k]; near = z["T"].between(9 / 365, 21 / 365); print(f"  {sym} {k:3} R2 {1 - e.var() / y.var():.2f}   typical error at 9-21 days {e[near].abs().median():.3f}{' (log)' if k == 'atm' else ''}")
    return C


def chain(sym, close, C, a, b):
    """A full set of model quotes: weekly expiries on Fridays, strikes every 0.5%, mid prices (spreads are added later)."""
    close = close[a:b]; D = close.index.intersection(level[sym].dropna().index).intersection(heat.dropna().index); d = (D.to_numpy().astype("datetime64[D]") - EPOCH).astype(int); S = close.reindex(D).to_numpy(); r = RATE.reindex(D, method="ffill").fillna(0).to_numpy(); lv, ht = level[sym].reindex(D).to_numpy(), heat.reindex(D).to_numpy()
    fri = (4 - D.weekday.to_numpy()) % 7; m = np.arange(-120, 81); rows = []
    for w in range(4):
        dte = fri + 7 * w; ok = (dte >= 1) & (dte <= 21); T = np.maximum(dte, 1) / 365; A = features(lv, ht, T); atm, sb, sc = np.exp(A @ C["atm"]), A @ C["b"], A @ C["c"]; j0 = np.rint(np.log(S) / .005).astype(int)
        j = j0[ok, None] + m[None]; K = np.round(np.exp(j * .005), 3); F = S * np.exp((r - .015) * T); x = np.clip(np.log(K / F[ok, None]) / (atm[ok, None] * np.sqrt(T[ok, None])), -4, 4); iv = atm[ok, None] * np.clip(1 + sb[ok, None] * x + sc[ok, None] * x * x, .5, 3.); Tt, Ff, rt = (np.repeat(v[ok], len(m)) for v in (T, F, r)); k, iv = K.ravel(), iv.ravel()
        for cp in (1, -1):
            cc = np.full(len(k), cp); p = np.exp(-rt * Tt) * price(Ff, k, Tt, 0., 0., iv, cc); rows.append(pd.DataFrame({"d": np.repeat(d[ok], len(m)), "e": np.repeat((d + dte)[ok], len(m)), "k": k, "cp": cc, "bid": np.maximum(p, 1e-4), "ask": np.maximum(p, 1e-4), "delta": greeks(Ff, k, Tt, 0., 0., iv, cc)["delta"]}))
    t = pd.concat(rows, ignore_index=True); ky = key(t.e, t.k, t.cp); o = np.lexsort((ky, t.d)); c = {n: t[n].to_numpy()[o] for n in t}; days, start = np.unique(c["d"], return_index=True); return Chain(sym, days, np.append(start, len(o)), c, ky[o])


def trades(sym, close, C, a, b):
    ch = chain(sym, close, C, a, b); modernize(ch, close, spread_table(sym)); P = build_panel(ch, close, structures=KINDS, buckets=("w2",), cross=1.0, commission=0.0, fees=.05); return attach(P, close, cb.vix, cb.vix3m)


def run(D, dates): E = eligible(D, SPEC); return simulate(E, dates, SPEC, EX.exit_day(*paths(E))) + (E,)
def line(eq, L, a=None, b=None):
    s = stats(eq, a, b); l = L if a is None else L[(L.entry >= a) & (L.entry <= b)]; return {"trades": len(l), "win%": 100 * (l.r > 0).mean(), "avg r%": 100 * l.r.mean(), **s}


print("Smile model"); C = {s: fit(s) for s in ("SPY", "QQQ")}
print("\n1. Check against real quotes, 2011-2022 (same rules, same exit policy)")
real = pd.concat([attach(pd.read_parquet(f"data/panel_{s}_synth.parquet"), etf[s], cb.vix, cb.vix3m) for s in ("SPY", "QQQ")], ignore_index=True); model = pd.concat([trades(s, etf[s], C[s], "2010-12-01", "2022-12-31") for s in ("SPY", "QQQ")], ignore_index=True)
dates = pd.DatetimeIndex(etf["SPY"]["2011":].index); inside = lambda D: D[(D.date >= "2011-01-01")]; er, Lr, Er = run(inside(real), dates); em, Lm, Em = run(inside(model), dates); print(pd.DataFrame({"real quotes": line(er, Lr), "model quotes": line(em, Lm)}).T.round(2).to_string()); J = Er.merge(Em, on=["date", "sym", "struct"], suffixes=("", "_m")); print(f"same-day trades compared: {len(J)}; correlation of the 5-day result {J.V5.corr(J.V5_m):.3f}; average {100 * J.V5.mean():+.1f}% real, {100 * J.V5_m.mean():+.1f}% model; daily account returns correlate {er.pct_change().corr(em.pct_change()):.3f}")
for st, g in J.groupby("state"): print(f"   {st:6} n {len(g):4}  real {100 * g.V5.mean():+5.1f}%  model {100 * g.V5_m.mean():+5.1f}%  corr {g.V5.corr(g.V5_m):.2f}")
y = pd.DataFrame({"real": er.groupby(er.index.year).last(), "model": em.groupby(em.index.year).last()}); print("yearly return %:", (100 * (y / y.shift().fillna(1) - 1)).round(1).T.to_string())
early = real[(real.date >= "2008-01-01") & (real.date < "2011-01-01")]; old = pd.concat([trades("SPY", idx["SPX"], C["SPY"], "1990-06-01", "2011-02-28"), trades("QQQ", idx["NDX"], C["QQQ"], "1990-06-01", "2011-02-28")], ignore_index=True)
J2 = eligible(early, SPEC).merge(old[old.sym == "SPY"], on=["date", "sym", "struct"], suffixes=("", "_m")).dropna(subset=["V5", "V5_m"]); print(f"the few real quotes of 2008-2010: {len(J2)} trades, correlation {J2.V5.corr(J2.V5_m):.2f}, average {100 * J2.V5.mean():+.1f}% real, {100 * J2.V5_m.mean():+.1f}% model")
print("\n2. The missing years"); d2 = pd.DatetimeIndex(idx["SPX"]["1991-01-01":"2010-12-31"].index); eo, Lo, Eo = run(old[(old.date >= "1991-01-01") & (old.date <= "2010-12-31")], d2)
H = pd.DataFrame({"system": eo, "SPX": idx["SPX"].reindex(d2), "NDX": idx["NDX"].reindex(d2)}); rows = []
for a, b in (("1991", "1999"), ("2000", "2002"), ("2003", "2007"), ("2008", "2009"), ("1991", "2007"), ("1991", "2010")): rows.append({"years": f"{a}-{b}", **line(eo, Lo, a, f"{b}-12-31"), "SPX CAGR%": stats(H.SPX, a, b)["CAGR%"], "SPX DD%": stats(H.SPX, a, b)["maxDD%"], "NDX CAGR%": stats(H.NDX, a, b)["CAGR%"], "NDX DD%": stats(H.NDX, a, b)["maxDD%"]})
print(pd.DataFrame(rows).round(2).to_string(index=False)); y = H.groupby(H.index.year).last(); y = (100 * (y / y.shift() - 1)); y.iloc[0] = 100 * (H.groupby(H.index.year).last().iloc[0] / H.iloc[0] - 1); print(y.round(1).T.to_string()); print("by state:", {k: f"{len(g)} trades, {100 * (g.r > 0).mean():.0f}% won, {100 * g.r.mean():+.1f}%" for k, g in Lo.groupby("state")})
dd = eo / eo.cummax() - 1; t = dd.idxmin(); top = eo[:t].idxmax(); print(f"worst fall {100 * dd.min():.1f}% from {top.date()} to {t.date()}"); g = Lo[(Lo.entry >= "2008-01-01") & (Lo.entry <= "2009-06-30")]; print("2008 to mid-2009 by state:", {k: f"{len(x)} trades, {100 * x.r.mean():+.1f}%, sum of risk units {x.r.sum():+.1f}" for k, x in g.groupby("state")}); print("worst 5 trades of that time:\n", g.nsmallest(5, "r")[["entry", "exit", "sym", "state", "r"]].to_string(index=False))
risks = (.01, .02, .03, .04, .05, .06, .07, .08, .10, .12, .15, .20); fall = {}; ex = EX.exit_day(*paths(Eo))
for k in risks: z = simulate(Eo, d2, Spec(risk=k, cap_total=min(12 * k, .9)), ex)[0]["2008-01-01":"2009-12-31"]; fall[k] = 100 * (z / z.cummax() - 1).min()
print("worst fall in 2008 by risk per trade:", {f"{k:.0%}": round(v) for k, v in fall.items()})
u = simulate(Eo, d2, Spec(risk=.01, cap_total=.12), ex)[0]; pd.DataFrame({"equity": eo, "unit": u}).to_parquet("data/rebuilt_equity.parquet"); Lo.to_parquet("data/rebuilt_trades.parquet"); Eo.to_parquet("data/rebuilt_eligible.parquet"); Er.to_parquet("data/real_eligible.parquet")
json.dump({"fall_2008": {str(k): round(float(v), 1) for k, v in fall.items()}, "check": {"n": len(J), "corr": round(float(J.V5.corr(J.V5_m)), 3), "real": round(100 * float(J.V5.mean()), 1), "model": round(100 * float(J.V5_m.mean()), 1), "early_n": len(J2), "early_corr": round(float(J2.V5.corr(J2.V5_m)), 2)}, "worst": {"fall": round(100 * float(dd.min()), 1), "from": str(top.date()), "to": str(t.date())}}, open("data/rebuilt.json", "w"), indent=1)
