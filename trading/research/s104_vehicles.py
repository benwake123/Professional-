"""Same machine-learning gate, every option structure: which vehicle turns the signal into the best income stream? Two scores: exits at the close only, and intraday."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from s97_sleeves import EX, streams, sr
from optedge.backtest.fast import barriers
pd.set_option("display.width", 230); T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); eras = [(1998, 2003), (2004, 2010), (2011, 2016), (2017, 2022)]; Q = pd.read_parquet("data/ml_scores.parquet"); m = yr >= 1998; rows = []; t0 = time.time()
masks = {}
for nm, tr, q in (("call score .5+", "call30 14d tp25", .5), ("call score .67+", "call30 14d tp25", .67), ("credit score .33+", "pcs10 7d tp90 sl1", .33)): x = Q[Q.trade == tr]; masks[nm] = {s: x[x.sym == s].set_index("date").score.reindex(dates).fillna(-1).to_numpy() >= q for s in T}
masks["always"] = {s: np.ones(len(dates), bool) for s in T}
for name, (kind, side, legs) in S.items():
    for dte in (7, 14, 21, 30, 45):
        ex = np.array(EX[kind]); P = {}
        for s in T: V, E, ML, MG, K = T[s].paths(legs, dte); u = -E if kind == "debit" else E if kind == "credit" else ML; R, X = barriers(V, u, ex[:, 0], ex[:, 1], ex[:, 2].astype(int), np.ones(len(ex), int), .10 if kind == "credit" else .02, ex[:, 3].astype(int)); P[s] = (V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML)
        for nm, mk in masks.items():
            x = sum(streams(*P[s], mk[s], 5) for s in T) / 10; a = sr(x[m]); e = [sr(x[(yr >= p) & (yr <= q)]) for p, q in eras]
            for g in range(len(ex)): rows.append((nm, name, side, dte, *ex[g], a[g], *(z[g] for z in e), 100 * x[m, g].mean() * 252, 100 * x[:, g].min()))
A = pd.DataFrame(rows, columns=["gate", "struct", "side", "dte", "tp", "sl", "tmax", "eod", "SR", "98-03", "04-10", "11-16", "17-22", "mean%", "worst day%"]); A.to_parquet("data/vehicles.parquet"); print(f"{len(A)} cells {time.time() - t0:.0f}s")
for nm in masks:
    for z in (1, 0): d = A[(A.gate == nm) & (A.eod == z)]; print(f"\n== {nm}, {'close-only' if z else 'intraday'} exits"); print(d.sort_values("SR", ascending=False).drop_duplicates(["struct"]).head(8).drop(columns=["gate", "eod"]).round(2).to_string(index=False))
