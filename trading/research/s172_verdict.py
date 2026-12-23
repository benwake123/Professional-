"""The decision rules of the third version (reports/PROTOCOL.md), applied to the two saved locked tests, and a check whether bad quotes could explain 2026: every trade of 2026 on real quotes next to the same trade on the model."""
from v3 import *
sr = lambda r: r.mean() / r.std() * 252 ** .5
if __name__ == "__main__":
    A, B = (pd.read_pickle(f"data/final3_{m}.pkl") for m in ("2023", "2026")); rows = []
    for v in (2, 3):
        for lv in LV[v]: r = pd.concat([x["eq"][v, lv].pct_change().fillna(0) for x in (A, B)]); e = (1 + r).cumprod(); rows.append({"v": v, "level": lv, "Sharpe 23-25": sr(A["eq"][v, lv].pct_change().fillna(0)), "Sharpe 26": sr(B["eq"][v, lv].pct_change().fillna(0)), "Sharpe both": sr(r), "a year %": 100 * (e.iloc[-1] ** (252 / len(e)) - 1), "worst fall %": 100 * (e / e.cummax() - 1).min(), "$1 became": e.iloc[-1]})
    show(rows); C = pd.concat([A["calls"], B["calls"]]); print("\ndouble size against single size:", C.groupby("size").result.agg(["size", "mean"]).round(1).to_dict("index")); S = pd.concat([A["sessions"].assign(y="23"), B["sessions"].assign(y="26")]); S = S[S["on"] == "filter days"]; S["w"] = S.n * S["avg%"]; g = S.groupby("calls")[["n", "w"]].sum(); print("week rule:", (g.w / g.n).round(1).to_dict()); T = pd.concat([A["bonds"], B["bonds"]])
    for k, nm in ((1, "bond calls"), (-1, "bond puts")): q = T[T.right == k].result; print(f"{nm}: {len(q)} trades, average {q.mean():+.1f}% (standard error {q.std() / len(q) ** .5:.1f})")
