"""State policy with structure and size chosen leave-one-year-out; full account simulation. 2008-2022, today's costs."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest.account import run, stats
from optedge.features.regime import classify
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; R, parts = {}, []
for sym in ("SPY", "QQQ"):
    R[sym] = classify(B[B.sym == sym].set_index("date").close, cb.vix, cb.vix3m); parts += [pd.read_parquet(f"data/panel_{sym}_synth.parquet"), pd.read_parquet(f"data/panel_{sym}_modern.parquet").query("struct in ['put_credit_30_15','put_credit_20_10','long_call_25']")]
P = pd.concat(parts, ignore_index=True); P = P[P.bucket.isin(["w2", "m1"]) & (P.date >= "2008-06-01")].reset_index(drop=True)
for h in range(1, 8): P[f"p{h}"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8)
dates = R["SPY"].index[(R["SPY"].index >= "2008-06-01")]; P["id"] = P.struct + " " + P.bucket
MENU = {"panic": ["bull_rr_25_30_10 w2", "bull_rr_35_35_10 w2", "bull_synth_50_15 w2", "long_call_35 w2", "put_credit_30_15 w2", "bull_rr_25_30_10 m1"], "dip": ["put_credit_20_10 w2", "put_credit_30_15 w2", "put_credit_35_10 w2", "put_credit_35_10 m1", "bull_rr_25_30_10 m1", "bull_rr_25_30_10 w2"],
        "up": ["long_call_35 w2", "bull_rr_35_35_10 w2", "bull_rr_25_30_10 w2", "put_credit_35_10 w2", "long_call_35 m1"], "down": ["bull_rr_25_30_10 w2", "long_call_35 w2", "put_credit_35_10 w2"]}
F = np.linspace(0, .6, 121)
def kelly(r, crash=.015):                                          # numerical growth optimum with 1.5% extra probability of a total loss
    g = np.array([(1 - crash) * np.log1p(np.maximum(f * r, -.98)).mean() + crash * np.log1p(-min(f, .98)) for f in F]); i = g.argmax(); return F[i], g[i]
def build(delay, h, menu=MENU, k0=25, by="sr", scale=.25, skip=("down",), syms=("SPY", "QQQ"), cap=.10):
    X = P[P.sym.isin(syms)].copy()
    for s in syms: m = X.sym == s; X.loc[m, "state"] = R[s].state.shift(delay).reindex(X.date[m]).to_numpy()
    rows, picks = [], []
    for Y in range(2008, 2023):
        lo, hi = pd.Timestamp(Y, 1, 1) - pd.Timedelta(days=12), pd.Timestamp(Y, 12, 31) + pd.Timedelta(days=12); A = X[(X.date < lo) | (X.date > hi)]; T = X[X.date.dt.year == Y]
        for st, m in menu.items():
            if st in skip: continue
            for s in syms:
                best = (0., None, 0.)
                for i in m:
                    a = A[(A.id == i)]; x, own = a[a.state == st], a[(a.state == st) & (a.sym == s)][f"p{h}"].dropna(); pool, base = x[f"p{h}"].dropna(), a[f"p{h}"].dropna()
                    if len(own) < 30: continue
                    n1, n2 = len(own) / h, len(pool) / h / 1.3; mu = (n1 * own.mean() + n2 * pool.mean() + k0 * base.mean()) / (n1 + n2 + k0); r = pool.to_numpy() - pool.mean() + mu; f, g = kelly(r)    # shrink towards both-ETF and all-state averages
                    q = mu / r.std() if by == 'sr' else g
                    if g > 0 and q > best[0]: best = (q, i, f)
                picks.append((Y, st, s, best[1], round(best[2], 3), round(best[0] * 1e4, 1)))
                if best[1]: t = T[(T.state == st) & (T.sym == s) & (T.id == best[1])].copy(); t["frac"] = np.minimum(best[2] * scale / (h * len(syms)), cap); rows.append(t)
    return pd.concat(rows), pd.DataFrame(picks, columns=["Y", "state", "sym", "pick", "kelly", "g"])
out, keep = [], {}
def row(tag, eq, L):
    o = {**tag, "trades/yr": len(L) / (len(dates) / 252), "win%": 100 * (L.r > 0).mean(), **stats(eq)}
    for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022")): o[f"SR {a[2:]}-{b[2:]}"] = stats(eq, a, b)["Sharpe"]
    y = eq.groupby(eq.index.year).last(); y = y / y.shift().fillna(1) - 1; o["yrs>0"] = (y > 0).sum(); o["best yr%"], o["worst yr%"] = 100 * y.max(), 100 * y.min(); return o
for by in ("sr", "growth"):
    for delay in (0, 1):
        for h in (3, 5):
            for scale in (.25, .5): T, K = build(delay, h, by=by, scale=scale); eq, L = run(T, dates, hold=h, cap_total=.60, cap_day=.20); keep[(by, delay, h, scale)] = (eq, K, L); out.append(row({"pick by": by, "entry": "same close" if delay == 0 else "next day", "hold": h, "kelly x": scale}, eq, L))
print(pd.DataFrame(out).round(2).to_string(index=False)); eq, K, L = keep[("sr", 0, 5, .5)]
print("\npicks (folds) and average raw Kelly:"); print(K.groupby(["state", "sym"]).agg(pick=("pick", lambda x: x.value_counts().head(3).to_dict()), kelly=("kelly", "mean")).to_string())
print("\nablation (pick by sr, same close, hold 5, 0.5x):"); rows = []
for nm, kw in {"all states": {}, "only panic": {"skip": ("down", "dip", "up")}, "only dip": {"skip": ("down", "panic", "up")}, "only uptrend": {"skip": ("down", "panic", "dip")}, "panic + dip": {"skip": ("down", "up")}, "also trade downtrends": {"skip": ()}, "SPY only": {"syms": ("SPY",)}, "QQQ only": {"syms": ("QQQ",)}}.items(): T, _ = build(0, 5, scale=.5, **kw); eq, L = run(T, dates, hold=5, cap_total=.6, cap_day=.2); rows.append(row({"variant": nm}, eq, L))
print(pd.DataFrame(rows).round(2).to_string(index=False))
