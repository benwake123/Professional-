"""You can only trade whole contracts. What does that do to accounts of different sizes at today's ETF prices? Development years only."""
from research.dev_common import *
NOW = {"SPY": 728.7, "QQQ": 675.0}; E = eligible(D0, Spec()); ex = loyo_exit(E); print("max loss of one contract at today's prices ($):"); one = 100 * E.maxloss / E.spot * E.sym.map(NOW); print(one.groupby([E.state, E.sym]).describe()[["count", "25%", "50%", "75%", "max"]].round(0).to_string())
def sim(acct, risk, mode, cap=12):
    V = pd.DataFrame(E[[f"V{h}" for h in range(1, 8)]].to_numpy(float)).ffill(axis=1).fillna(0.).to_numpy(); pos = dates.get_indexer(E.date); by = {}
    for i, d in enumerate(pos): by.setdefault(d, []).append(i)
    c, sym, st = one.to_numpy() / acct, E.sym.to_numpy(), E.state.to_numpy(); cash, eq, live, n_tr, skipped, used = 1.0, np.ones(len(dates)), [], 0, 0, []
    for d in range(len(dates)):
        keep, mtm = [], 0.
        for i, d0, amt in live:
            v = amt * V[i, d - d0 - 1]
            if d - d0 >= ex[i]: cash += v
            else: mtm += v; keep.append((i, d0, amt))
        live = keep; Q = max(cash + mtm, 1e-9); eq[d] = Q
        if Q < .02: eq[d:] = Q; break
        for i in by.get(d, ()):
            g = ("up",) if st[i] == "up" else ("panic", "dip", "stale"); n = sum(sym[j] == sym[i] and st[j] in g for j, _, _ in live); room = cap * risk - sum(a for _, _, a in live) / Q; want = min(risk * SIZE[st[i]], room)
            if n >= S.MAX_OPEN[st[i]] or want <= 1e-4: continue
            k = want * Q / c[i]; k = np.floor(k + 1e-9) if mode == "down" else np.rint(k) if mode == "nearest" else k
            if mode == "nearest" and k * c[i] / Q > room + 1e-9: k = np.floor(want * Q / c[i])
            if k <= 0: skipped += 1; continue
            live.append((i, d, k * c[i])); n_tr += 1; used.append(k * c[i] / Q / SIZE[st[i]])
    return pd.Series(eq, dates), n_tr, skipped, np.mean(used) if used else np.nan
import optedge.strategy as S
from optedge.strategy import SIZE
rows = []
for risk in (.03, .04):
    for mode, accts in (("exact", (1e9,)), ("down", (5e4, 1e5, 2e5, 5e5)), ("nearest", (2.5e4, 5e4, 1e5, 2e5, 5e5))):
        for a in accts: eq, n, sk, u = sim(a, risk, mode); z = stats(eq); rows.append({"risk": f"{risk:.0%}", "rounding": mode, "account": "any" if mode == "exact" else f"${a:,.0f}", "Sharpe": z["Sharpe"], "CAGR%": z["CAGR%"], "maxDD%": z["maxDD%"], "trades": n, "too small to trade": sk, "real risk per full trade": f"{100 * u:.1f}%"})
print(pd.DataFrame(rows).round(2).to_string(index=False))
