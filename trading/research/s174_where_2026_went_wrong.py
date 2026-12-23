"""After the test: where did 2026 lose its money? The trades of version 2 and 3 by ETF, on real quotes and on the model, and by month. Changes no rule."""
import time; from v3 import *; from real26 import Market
if __name__ == "__main__":
    b = World("2026"); b.markets = {"TLT": Market("TLT", "2026-01-01", "2026-12-22", "after the test: where 2026 lost")}; rows = []; keep = {}
    for v in (2, 3):
        for real in (True, False):
            T, P = b.trades(v, real, bond=False); m = np.asarray(b.D[T.day0] >= "2026-01-20"); T = T[m].reset_index(drop=True); P = P[m]; r = 100 * P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1] / T.cost.to_numpy(); T["r"] = r; T["date"] = b.D[T.day0]; keep[v, real] = T
            for (s, k), g in T.groupby(["sym", "kind"]): rows.append({"version": v, "prices": "real" if real else "model", "etf": s, "trade": "calls" if k == CALL else "spreads", "n": len(g), "avg%": g.r.mean(), "win%": 100 * (g.r > 0).mean(), "cost $": g.cost.median()})
    print("since January 20, when both ETFs have real quotes"); show(rows)
    a, c = keep[2, True], keep[2, False]; q = a[a.kind == CALL].merge(c[c.kind == CALL], on=["date", "sym"], suffixes=("_real", "_model")); print("\nsame calls, real against model:", len(q), "real", round(q.r_real.mean(), 1), "model", round(q.r_model.mean(), 1), "correlation", round(q.r_real.corr(q.r_model), 2), "cost real/model", round((q.cost_real / q.cost_model).median(), 3)); print(q.groupby([q.date.dt.month, "sym"])[["r_real", "r_model"]].mean().round(0).unstack().to_string())
    px = pd.read_parquet("data/bars.parquet"); px = px[px.sym.isin(["SPY", "QQQ"]) & (px.date >= "2025-12-31")].pivot(index="date", columns="sym", values="adj"); print("\nindex by month, %"); print((100 * px.resample("ME").last().pct_change()).round(1).T.to_string())
