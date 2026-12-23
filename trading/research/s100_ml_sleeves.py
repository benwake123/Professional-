"""The machine-learning gate as a real income stream: walk-forward predictions, thresholds taken only from the past, daily marks, all costs."""
import sys, time, numpy as np, pandas as pd, warnings, contextlib, io
warnings.filterwarnings("ignore"); from joblib import Parallel, delayed
sys.path.insert(0, "research"); import lab
from s93_barriers import S
from s97_sleeves import streams, sr
from s99_ml_filter import one, D
from s98_signals import TR
from optedge.backtest.fast import barriers

if __name__ == "__main__":
    t0 = time.time(); T, cb, vix, ohlc = lab.tapes(); dates = T["SPY"].dates; yr = dates.year.to_numpy(); eras = [("98-03", 1998, 2003), ("04-10", 2004, 2010), ("11-16", 2011, 2016), ("17-22", 2017, 2022)]; ts = list(TR)[:4]
    out = Parallel(18)(delayed(one)(t, y) for t in ts for y in range(1996, 2023)); k = 0; pd.set_option("display.width", 200); rows = []; keep = {}
    for t in ts:
        P = pd.concat(out[k:k + 27]).set_index("i"); k += 27; d = D.loc[P.index, ["date", "sym", "state"]].assign(**P); z = d[["gbm", "ridge", "logit"]]
        d = d.sort_values("date"); roll = lambda s: s.rolling(1500, min_periods=300).rank(pct=True); d["score"] = pd.concat([roll(d[m]) for m in z], axis=1).mean(axis=1); d["score"] = roll(d.score); keep[t] = d
        st, dte, tp, sl, tm, eod = TR[t]
        for q in (0., .33, .5, .67, .8):
            tot = 0; active = 0
            for s in T:
                V, E, ML, MG, K = T[s].paths(S[st][2], dte); kd = S[st][0]; u = -E if kd == "debit" else E; R, X = barriers(V, u, np.array([tp]), np.array([sl]), np.array([tm]), np.array([1]), .1 if kd == "credit" else .02, np.array([eod])); sc = d[d.sym == s].set_index("date").score.reindex(dates).to_numpy(); ok = np.nan_to_num(sc, nan=-1) >= q; x = streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, ok, 5)[:, 0]; tot = tot + x / 10; active += ok.sum()
            m = yr >= 1998; rows.append({"trade": t, "min score": q, "days traded": active, "SR": sr(tot[m, None])[0], **{n: sr(tot[(yr >= a) & (yr <= b), None])[0] for n, a, b in eras}, "mean%/yr": 100 * tot[m].mean() * 252, "worst day%": 100 * tot[m].min()})
    print(pd.DataFrame(rows).round(2).to_string(index=False)); pd.concat([v.assign(trade=k) for k, v in keep.items()]).to_parquet("data/ml_scores.parquet"); print(f"{time.time() - t0:.0f}s")
