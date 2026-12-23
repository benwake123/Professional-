"""After the test of version 3: are calls dearer than they used to be, and does that matter? Price of the 20-delta call on real quotes against the model of 1990-2022 (same VIX, term structure and skew),
by year, and the result of calls by how dear they were compared with the last year. 2023-2026 are no longer unseen; they are shown separately."""
import time; from v3 import *
def rich(b):
    """Real price / model price of the 20-delta three-week call, per ETF and day."""
    out = {}
    for s in ("SPY", "QQQ"):
        a, m = b.results(s, True, CALL, 20, 21, "w3", (.5, .6)), b.results(s, False, CALL, 20, 21, "w3", (.5, .6)); out[s] = pd.Series(a[3] * a[5] / (m[3] * m[5]), b.D)
    return pd.DataFrame(out)
def trades(b, on, hold=5):
    """Every call of version 2 (exits +50/-60/5 sessions), with its result."""
    R = []
    for s in ("SPY", "QQQ"):
        T, P = b.engine(s, True, on(b.sc[s]), 1., 99, **CALL0 | dict(hold=hold)); R.append(pd.DataFrame({"date": b.D[T.day0], "sym": s, "r": 100 * P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy(), "score": b.sc[s][T.day0], "size": b.size[T.day0]}))
    return pd.concat(R)
if __name__ == "__main__":
    t0 = time.time(); Rs, Ts = [], []
    for w, a, z in (("dev", "2011-01-03", "2022-12-23"), ("2023", "2023-01-03", "2025-12-23"), ("2026", "2026-01-02", "2026-12-21")):
        b = World(w); q = rich(b)[a:z]; Rs.append(q); t = trades(b, lambda x: x >= 0); Ts.append(t[(t.date >= a) & (t.date <= z)])
    Q, T = pd.concat(Rs), pd.concat(Ts); print("real price / model price of a 20-delta call, median by year"); print(Q.groupby(Q.index.year).median().round(2).T.to_string())
    rel = Q / Q.rolling(250, min_periods=60).median().shift(); L = Q.stack().rename("dear"); L2 = rel.stack().rename("dear_rel"); T = T.set_index(["date", "sym"]).join(L).join(L2).reset_index(); T["era"] = np.select([T.date < "2017", T.date < "2023", T.date < "2026"], ["2011-16", "2017-22", "2023-25"], "2026")
    for c, cuts in (("dear", [0, .9, 1., 1.1, 1.2, 9]), ("dear_rel", [0, .93, .98, 1.02, 1.07, 9])):
        for nm, k in (("all days", T.score >= 0), ("filter days", T.score >= .5)): g = T[k].assign(bin=pd.cut(T[k][c], cuts)); print(f"\n{c}, {nm}: average result %, by era"); print(g.pivot_table(index="bin", columns="era", values="r", aggfunc="mean", observed=True, margins=True).round(1).to_string()); print(g.pivot_table(index="bin", columns="era", values="r", aggfunc="size", observed=True).to_string())
    print(f"{time.time() - t0:.0f}s")
