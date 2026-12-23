"""The gated call trade on REAL quotes, 2011-2022: 5-11 days to expiry, sold at the close once up 25%, at most 5 sessions, today's spreads. Daily-marked ladder, next to the model engine on the same days."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import lab
from s97_sleeves import streams, sr
from optedge.backtest import structures as st
from optedge.backtest.costs import modernize, spread_table
from optedge.backtest.fast import barriers
from optedge.data import chains
INF = 99.; G = pd.read_parquet("data/gate_scores.parquet"); T, cb, vix, ohlc = lab.tapes(); st.STRUCTURES.update({f"call_{d}": [(1, 1, d / 100, 1)] for d in (20, 30, 40, 50)}); R_ = {}
for s in ("SPY", "QQQ"):
    ch = chains.load(s, since="2010-12-15"); spot = pd.read_parquet("data/bars.parquet").query("sym==@s").set_index("date").close; modernize(ch, spot, spread_table(s)); R_[s] = st.build_panel(ch, spot, structures=[f"call_{d}" for d in (20, 30, 40, 50)], buckets=("w1", "w2"), cross=1., commission=0., fees=.05)
pc = [f"pnl{h}" for h in range(1, 8)]; dates = T["SPY"].dates; m = (dates >= "2011-01-01") & (dates <= "2022-12-31"); yr = dates.year.to_numpy()
for gate in ("v1", "score"):
    for d, bk, dte in ((20, "w1", 7), (30, "w1", 7), (40, "w1", 7), (50, "w1", 7), (30, "w2", 14)):
        for q in (.5, .67):
            real = mod = 0; r_, m_, n_ = [], [], 0
            for s in T:
                sc = G[G.sym == s].set_index("date")[gate].reindex(dates).fillna(-1).to_numpy(); p = R_[s]; p = p[(p.struct == f"call_{d}") & (p.bucket == bk)].drop_duplicates("date").set_index("date").reindex(dates); V = p[pc].to_numpy(float); V = np.where(np.isfinite(V), V, np.nan); Z = np.repeat(V[:, :, None], 4, axis=2).astype(np.float32); R, X = barriers(Z, p.maxloss.fillna(0).to_numpy(), np.array([.25]), np.array([INF]), np.array([5]), np.array([1]), 0., np.array([1])); ok = (sc >= q) & m & np.isfinite(R[:, 0]); real = real + streams(V, R.astype(float), X.astype(np.int64), p.maxloss.fillna(1).to_numpy(), ok, 5)[:, 0] / 10; r_.append(R[ok, 0] / p.maxloss.to_numpy()[ok]); n_ += ((sc >= q) & m).sum()
                V, E, ML, MG, K = T[s].paths([(1, 1, d / 100, 1)], dte); R, X = barriers(V, -E, np.array([.25]), np.array([INF]), np.array([5]), np.array([1]), .02, np.array([1])); mod = mod + streams(V[:, :, 3].astype(float), R.astype(float), X.astype(np.int64), ML, ok, 5)[:, 0] / 10; m_.append(R[ok, 0] / ML[ok])
            r, mm = np.concatenate(r_), np.concatenate(m_); f = lambda x: f"{sr(x[m, None])[0]:.2f} (" + " ".join(f"{sr(x[(yr >= a) & (yr <= a + 2), None])[0]:.2f}" for a in (2011, 2014, 2017, 2020)) + ")"
            print(f"{gate:5} {d}-delta {dte}d score>={q}: real n {len(r)} of {n_}  win {100 * (r > 0).mean():.0f}%  avg {100 * r.mean():+.1f}%  Sharpe {f(real)}  mean/yr at full ladder {100 * real[m].mean() * 252:.0f}%  | model avg {100 * np.nanmean(mm):+.1f}%  Sharpe {f(mod)}")
