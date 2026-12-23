"""Would a simple crash brake have helped? Exploration after the unseen test, on 1991-2010 (rebuilt quotes) and 2011-2022 (real quotes).
A brake is only worth having if it helps in BOTH halves and does not hang on one setting. Nothing here changed the strategy."""
import json, numpy as np, pandas as pd
from optedge import config
from optedge.backtest.account import stats
from optedge.mdp.exit_policy import ExitMDP
from optedge.strategy import MAX_OPEN, SIZE, paths
cb = pd.read_parquet("data/cboe.parquet"); X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; EX = ExitMDP(); EX.coef = {int(h): np.array(b) for h, b in json.load(open("optedge/mdp/exit_coef.json")).items()}
C = {s: X[X.sym == k].set_index("date").close.sort_index() for s, k in (("SPY", "SPX"), ("QQQ", "NDX"))}; trend = {s: C[s] / C[s].rolling(200).mean() - 1 for s in C}; vix = cb.vix.dropna()
def simulate(D, dates, ex, mult, brake=None, risk=.04, cap=.48):
    """The account simulation with two hooks: a size multiplier per trade, and `brake` = (fall from peak, size factor while below it)."""
    V = pd.DataFrame(D[[f"V{h}" for h in range(1, 8)]].to_numpy(float)).ffill(axis=1).fillna(0.).to_numpy(); pos = dates.get_indexer(D.date); by = {}
    for i, d in enumerate(pos):
        if d >= 0: by.setdefault(d, []).append(i)
    sym, st = D.sym.to_numpy(), D.state.to_numpy(); cash, peak, eq, live = 1., 1., np.ones(len(dates)), []
    for d in range(len(dates)):
        keep, mtm = [], 0.
        for i, d0, a in live:
            h = d - d0; v = a * V[i, h - 1]
            if h >= ex[i]: cash += v
            else: mtm += v; keep.append((i, d0, a))
        live = keep; E = max(cash + mtm, 1e-9); eq[d] = E; peak = max(peak, E); b = brake[1] if brake and E / peak - 1 < -brake[0] else 1.
        for i in by.get(d, ()):
            g = ("up",) if st[i] == "up" else ("panic", "dip", "stale"); n = sum(sym[j] == sym[i] and st[j] in g for j, _, _ in live); f = min(risk * SIZE[st[i]] * mult[i] * b, cap - sum(a for *_, a in live) / E)
            if n < MAX_OPEN[st[i]] and f > 1e-4: live.append((i, d, f * E))
    return pd.Series(eq, dates)
P = {}
for nm, f, a, b in (("1991-2010 rebuilt", "rebuilt", "1991", "2010"), ("2011-2022 real", "real", "2011", "2022")):
    D = pd.read_parquet(f"data/{f}_eligible.parquet").reset_index(drop=True); d = pd.DatetimeIndex(C["SPY"][a:b].index); D = D[D.date.isin(d)].reset_index(drop=True); tr = np.array([trend[s].get(x, np.nan) for s, x in zip(D.sym, D.date)]); P[nm] = (D, d, EX.exit_day(*paths(D)), tr, vix.reindex(D.date).to_numpy())
one = lambda D, tr, v: np.ones(len(D)); stale = lambda D: (D.state == "stale").to_numpy(); stress = lambda D: D.state.isin(["stale", "panic", "dip"]).to_numpy()
R = [("none (the strategy)", one, None)] + [(f"halve size while {100 * x:.0f}% below peak", one, (x, .5)) for x in (.10, .15, .20)] + [(f"stop while {100 * x:.0f}% below peak", one, (x, .25)) for x in (.15, .20, .25)]
R += [("no lingering-stress trades", lambda D, tr, v: np.where(stale(D), 0., 1.), None), ("none of them below the 200-day average", lambda D, tr, v: np.where(stale(D) & (tr < 0), 0., 1.), None), ("half size of them below the average", lambda D, tr, v: np.where(stale(D) & (tr < 0), .5, 1.), None)]
R += [(f"no stress trades with VIX above {x}", lambda D, tr, v, x=x: np.where(stress(D) & (v > x), 0., 1.), None) for x in (35, 45, 55)] + [(f"stress size falls as VIX rises above {x}", lambda D, tr, v, x=x: np.where(stress(D), np.minimum(1, x / v), 1.), None) for x in (20, 30)]
rows = []
for name, m, b in R:
    o = {"brake": name}
    for nm, (D, d, ex, tr, v) in P.items(): e = simulate(D, d, ex, m(D, tr, v), b); z = stats(e); o |= {f"{nm[:9]} CAGR": z["CAGR%"], f"{nm[:9]} Sharpe": z["Sharpe"], f"{nm[:9]} worst": z["maxDD%"]}
    rows.append(o)
print(pd.DataFrame(rows).round(2).to_string(index=False))
