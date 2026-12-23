"""Four market states -> structure and size, learned leave-one-year-out. States were validated on 1990-2007 index data. Today's costs, 2008-2022."""
import itertools, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.evaluate import load_panel
P = load_panel(["SPY", "QQQ"], "_modern", config.VALID_END); cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); C = B[(B.date <= config.VALID_END) & B.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="close")
l = np.log(C); sd = l.diff().rolling(63).std(); v = cb.vix.reindex(C.index).ffill(); v3 = cb.vix3m.reindex(C.index)
pan = ((v > v3) | (v3.isna() & (v / v.rolling(63).mean() > 1.22)))                         # curve inverted; before VIX3M existed use VIX 22% above its 3-month mean
S = {}
for s in ("SPY", "QQQ"):
    up, dip = l[s] > np.log(C[s].rolling(200, min_periods=150).mean()), l[s].diff(5) / (sd[s] * np.sqrt(5)) < -1
    S[s] = pd.Series(np.select([pan, up & dip, up], ["panic", "dip", "up"], "down"), C.index)
P["state"] = np.where(P.sym == "SPY", S["SPY"].reindex(P.date).to_numpy(), S["QQQ"].reindex(P.date).to_numpy()); P["era"] = np.select([P.date <= "2013-12-31", P.date <= "2018-12-31"], ["08-13", "14-18"], "19-22")
MENU = [("long_call_50", "w2"), ("long_call_35", "w2"), ("long_call_35", "m1"), ("put_credit_30_15", "w2"), ("put_credit_40_20", "w2"), ("put_credit_20_10", "w2")]
for h in (3, 5):
    P["r"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.5, 8); A = 252 / h; rows = []
    for st, g in P.groupby("state"):
        for m in MENU:
            k = g[(g.struct == m[0]) & (g.bucket == m[1])]; o = {"state": st, "structure": " ".join(m), "days": k.date.nunique()}
            for s in ("SPY", "QQQ"): z = k[k.sym == s]; o[s] = "/".join(f"{100 * z[z.era == e].r.mean():+.0f}" for e in ("08-13", "14-18", "19-22")) + f" SR{z.r.mean() / z.r.std() * np.sqrt(A):+.1f}"
            rows.append(o)
    print(f"\nhold {h} sessions: mean % by era, Sharpe while in state"); print(pd.DataFrame(rows).to_string(index=False))
    # leave-one-year-out: per state choose structure by shrunk Sharpe, size = shrunk mean/var; portfolio = average of the two ETFs
    W = {m: P[(P.struct == m[0]) & (P.bucket == m[1])].pivot_table(index="date", columns="sym", values="r") for m in MENU}; idx = W[MENU[0]].index; st = {s: S[s].reindex(idx) for s in ("SPY", "QQQ")}; res = {}
    for k0 in (10, 30):
        pnl = pd.DataFrame(0., idx, ["SPY", "QQQ"]); pick = {}
        for Y in sorted(set(idx.year)):
            te = idx.year == Y; a, b = idx[te][0] - pd.Timedelta(days=12), idx[te][-1] + pd.Timedelta(days=12); tr = ~((idx >= a) & (idx <= b))
            for c in ("panic", "dip", "up", "down"):
                best = (0, None, 0)
                for m in MENU:
                    x = pd.concat([W[m][s].reindex(idx)[tr & (st[s] == c)] for s in ("SPY", "QQQ")]).dropna(); al = pd.concat([W[m][s].reindex(idx)[tr] for s in ("SPY", "QQQ")]).dropna(); n = len(x) / (2 * h); mu = (n * x.mean() + k0 * al.mean()) / (n + k0); sg = x.std() if len(x) > 30 else al.std()
                    if mu / sg > best[0]: best = (mu / sg, m, mu / sg ** 2)
                pick.setdefault(c, []).append(best[1])
                if best[1]:
                    for s in ("SPY", "QQQ"): q = te & (st[s] == c).to_numpy(); pnl.loc[q, s] = (best[2] * W[best[1]][s].reindex(idx)[q]).fillna(0)
        p = pnl.mean(axis=1); sr = lambda x: x.mean() / x.std() * np.sqrt(A); print(f"  LOYO policy k0={k0}: year Sharpe {sr(p):.2f} | " + " ".join(f"{a}-{b}: {sr(p[a:b]):.2f}" for a, b in (("2008", "2013"), ("2014", "2018"), ("2019", "2022"))) + f" | full-Kelly log growth/yr {A * np.log1p(np.maximum(p, -.95)).mean():.2f}", {c: pd.Series([" ".join(x) if x else "none" for x in v]).value_counts().head(2).to_dict() for c, v in pick.items()})
