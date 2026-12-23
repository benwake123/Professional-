"""The rebalancing gap (s166) as part of the filter instead of a tilt: alone, averaged with the filter's score, or as a second opinion. Whole account at equal risk, both periods; also call results by third of the gap."""
import time; from v3 import *; from s166_two_signals import closes, rebalancing, rank
if __name__ == "__main__":
    t0 = time.time(); s, b_ = closes(); th, mom = rebalancing(s, b_); w = World("dev"); D = w.D; n = len(D); i, left = week(D); h3 = np.maximum(np.minimum(left, 3), 1); t, p = w.bonds(); ex = [(t.assign(units=t.units * .08 / (.0125 / .0075)), p)]; ERA["M"] = (False, "1998-01-02", "2010-12-31"); g = rank(th).reindex(D).fillna(.5).to_numpy(); early = (i < 2) & (left >= 1); old = w.sc
    mixed = lambda a: {k: np.where(v >= 0, pd.Series(np.where(v >= 0, (1 - a) * v + a * g, np.nan), D).rolling(750, min_periods=250).rank(pct=True).fillna(-1).to_numpy(), -1.) for k, v in old.items()}
    for real, nm, a, z in ((False, "1998-2010, model", "1998", "2010"), (True, "2011-2022, real", "2011", "2022")):
        T, P = w.standard(real, call_on=lambda z_, d: (z_ >= 0) & early, call=dict(hold=h3)); k = ((T.kind == CALL) & (T.day0 >= D.searchsorted(a)) & (T.day0 < D.searchsorted(str(int(z) + 1)))).to_numpy(); r = 100 * P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1][k] / T.cost.to_numpy()[k]; q = pd.DataFrame({"r": r, "gap": pd.cut(g[T.day0.to_numpy()[k]], [0, 1 / 3, 2 / 3, 1.01], labels=["stocks heavy", "middle", "stocks light"], include_lowest=True), "score": pd.cut(T.score.to_numpy()[k], [0, .5, .67, .8, 1.01], right=False)}); print(f"\n{nm}: average result of early-week calls by gap and filter score, %"); print(q.pivot_table(index="gap", columns="score", values="r", aggfunc="mean", margins=True, observed=True).round(1).to_string()); print(q.pivot_table(index="gap", columns="score", values="r", aggfunc="size", observed=True).to_string())
    rows = []
    def add(nm, sc=old, **k):
        w.sc = sc; rows.append(w.row(nm, lambda real: w.standard(real, **dict(call_on=lambda z, d: (z >= .5) & early, call=dict(hold=h3), call_units=np.full(n, 1.667), extra=ex) | k))); w.sc = old
    add("version 3"); add("gap alone as score", {k: np.where(v >= 0, g, -1) for k, v in old.items()})
    for a in (.25, .5, .75): add(f"score and gap averaged, gap {a:.0%}", mixed(a))
    add("calls need score >= .5 or gap >= .67", call_on=lambda z, d: ((z >= .5) | (g >= .67)) & early); add("calls need score >= .5 and gap >= .33", call_on=lambda z, d: (z >= .5) & (g >= .33) & early); add("double size when gap >= .67", call_units=1.667 * np.where(g >= .67, 2., 1.)); add("double size when gap >= .67, one size for scores", call_units=1.667 * np.where(g >= .67, 2., 1.), steps=())
    show(rows); print(f"{time.time() - t0:.0f}s")
