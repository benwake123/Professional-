"""Which conditions known at the close make each trade better or worse? Rank correlation of ~40 features with the trade result, found on 1991-2010 and confirmed on 2011-2022.
Every trade opened on every day; the t-value uses weekly blocks because trades overlap."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from optedge.backtest.fast import barriers
pd.set_option("display.width", 230); INF = 99.
TR = {"call30 30d tp25": ("call_30", 30, .25, INF, 10, 0), "call30 14d tp25": ("call_30", 14, .25, INF, 5, 0), "pcs10 7d tp90 sl1": ("pcs_10_3", 7, .9, 1., 10, 0), "pcs25 7d tp50": ("pcs_25_10", 7, .5, INF, 7, 1), "put30 14d tp50": ("put_30", 14, .5, INF, 5, 0), "ccs25 14d tp50": ("ccs_25_10", 14, .5, INF, 10, 1)}


def table():
    T, cb, vix, ohlc = lab.tapes(); out = []
    for s in T:
        F = lab.features(s, ohlc, cb).reindex(T[s].dates); F["sym"] = s; F["fwd5"] = np.log(ohlc[lab.INDEX[s]].close).shift(-5).sub(np.log(ohlc[lab.INDEX[s]].close)) * 100
        for nm, (st, dte, tp, sl, tm, z) in TR.items():
            V, E, ML, MG, K = T[s].paths(S[st][2], dte); k = S[st][0]; u = -E if k == "debit" else E; R, X = barriers(V, u, np.array([tp]), np.array([sl]), np.array([tm]), np.array([1]), .1 if k == "credit" else .02, np.array([z])); F[nm] = R[:, 0] / ML; F[nm + "|h"] = X[:, 0]
        out.append(F)
    return pd.concat(out).rename_axis("date").reset_index()


if __name__ == "__main__":
    D = table(); D = D[D.date >= "1991"]; D.to_parquet("data/signal_table.parquet"); num = [c for c in D.columns if c not in ("date", "state", "sym", "fwd5", *TR, *[t + "|h" for t in TR])]
    D["g"] = D.state.replace({"panic": "fresh", "dip": "fresh"}); early, late = D.date < "2011", D.date >= "2011"
    def tic(d, f, t):
        x = d[[f, t, "date"]].dropna(); 
        if len(x) < 200: return np.nan, np.nan
        a, b = x[f].rank(pct=True) - .5, x[t].rank(pct=True) - .5; w = (a * b).groupby(x.date.dt.to_period("W")).sum(); return a.corr(b), w.mean() / w.std() * np.sqrt(len(w))
    for g in ("up", "fresh", "stale", "down"):
        d = D[D.g == g]; print(f"\n== {g} (n {len(d)}). Base average %:", {t: round(100 * d[t].mean(), 2) for t in TR})
        rows = []
        for f in num:
            r = {"feature": f}
            for t in ("fwd5", *TR): a, b = tic(d[early[d.index]], f, t), tic(d[late[d.index]], f, t); r[t] = f"{a[1]:+.1f}/{b[1]:+.1f}" if np.isfinite(a[1]) and np.isfinite(b[1]) else ""; r["_" + t] = min(abs(a[1]), abs(b[1])) if np.isfinite(a[1]) and np.isfinite(b[1]) and a[1] * b[1] > 0 else 0
            r["_m"] = max(r["_" + t] for t in ("fwd5", *TR)); rows.append(r)
        q = pd.DataFrame(rows).sort_values("_m", ascending=False).head(12); print(q[[c for c in q if not c.startswith("_")]].to_string(index=False))
