"""Shared tools for the gated call trade: real-quote and model-quote results of every trade, and the daily-marked ladder built from them."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "research"); import lab
from s97_sleeves import streams, sr
from optedge.backtest import structures as st
from optedge.backtest.costs import modernize, spread_table
from optedge.backtest.fast import barriers
from optedge.data import chains
INF = 99.; DELTAS = (20, 30, 40, 50); PNL = [f"pnl{h}" for h in range(1, 11)]


def by_session(P, ch, spot, legs, H=10):
    """Re-index marks from archive rows to trading sessions. The archive misses a few days (0.1 to 0.2%): a decision that falls on one is taken at the next quote, and a
    position that reaches expiry settles at the ETF's close. (Dropping such trades instead would quietly delete losers, because winners have already been sold by then.)"""
    n = sum(c.startswith("pnl") for c in P.columns); V = P[[f"pnl{h}" for h in range(1, n + 1)]].to_numpy(float); D = spot.index; i = D.get_indexer(P.date); a = ch.dates.get_indexer(P.date); exp = (P.date + pd.to_timedelta(P.dte, unit="D")).to_numpy(); S = spot.reindex(exp, method="ffill").to_numpy(); settle = P.entry.to_numpy(float) + sum(s * q * np.maximum(r * (S - P[f"k{l + 1}"].to_numpy(float)), 0) for l, (s, r, _, q) in enumerate(legs)); W = np.full((len(P), H + 6), np.nan)
    for h in range(1, H + 7):
        j = np.minimum(i + h, len(D) - 1); d = D[j].to_numpy(); t = ch.dates.get_indexer(D[j]) - a; done = d >= exp; live = ~done & (t >= 1) & (t <= n) & (i + h < len(D)); W[done, h - 1] = settle[done]; W[live, h - 1] = V[live, t[live] - 1]
    W = pd.DataFrame(W).bfill(axis=1).to_numpy()[:, :H]; return P.drop(columns=[c for c in P if c.startswith("pnl")]).assign(**{f"pnl{h + 1}": W[:, h] for h in range(H)})


def real_shapes(S, path, syms=("SPY", "QQQ", "IWM"), buckets=("w1", "w2"), until="2022-12-31", since="2010-12-15", unlock=None):
    """Every trade of every structure on real quotes with today's spreads, marked at each close for ten sessions. Cached."""
    if Path(path).exists(): return pd.read_parquet(path)
    st.STRUCTURES.update(S); out = []
    for s in syms:
        ch = chains.load(s, since=since, **({"unlock": unlock} if unlock else {})); spot = pd.read_parquet("data/bars.parquet").query("sym==@s").set_index("date").close; modernize(ch, spot, spread_table(s)); P = st.build_panel(ch, spot, structures=list(S), buckets=buckets, cross=1., commission=0., fees=.05, H=16, max_gap=40); P = P[P.date <= until]; out += [by_session(g.reset_index(drop=True), ch, spot, S[k]) for k, g in P.groupby("struct")]
    P = pd.concat(out); P.to_parquet(path); return P


def real_panel(): return real_shapes({f"call_{d}": [(1, 1, d / 100, 1)] for d in DELTAS}, "data/real_calls.parquet")


class Book:
    """Daily P&L of ladders of calls. `real=True` uses quotes of the option archive (2011-2022), else the price model (1990 on)."""
    def __init__(self, syms=("SPY", "QQQ"), until="2022-12-31"):
        self.T, self.cb, self.vix, self.ohlc = lab.tapes(until, syms=syms); self.dates = self.T["SPY"].dates; self.yr = self.dates.year.to_numpy(); self.syms = syms; P = real_panel(); self.until = until; self.R = {(s, st_, b): g.drop_duplicates("date").set_index("date").reindex(self.dates) for (s, st_, b), g in P.groupby(["sym", "struct", "bucket"])}; self._m = {}

    def trades(self, s, d, dte, G, real):
        """(closes, exit P&L, exit session, premium) for exit rules G = rows of (target, stop, max sessions, min sessions, close-only)."""
        G = np.atleast_2d(np.array(G, float))
        if real:
            p = self.R[s, f"call_{d}", "w1" if dte < 11 else "w2"]; V = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); Z = np.repeat(np.where(np.isfinite(V), V, np.nan)[:, :, None], 4, 2).astype(np.float32); u = np.nan_to_num(ml)
        else:
            if (s, d, dte) not in self._m: self._m[s, d, dte] = self.T[s].paths([(1, 1, d / 100, 1)], dte)
            Z, E, ml, _, _ = self._m[s, d, dte]; V = Z[:, :, 3].astype(float); u = np.nan_to_num(-E)
        R, X = barriers(Z, u, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), 0. if real else .02, np.ones(len(G), int) if real else G[:, 4].astype(int)); return V, R.astype(float), X.astype(np.int64), ml

    def ladder(self, score, d=30, dte=7, G=((.25, INF, 5, 1, 1),), q=.5, real=False, cap=5, syms=None):
        """Daily P&L in units of total premium at a full ladder; also the list of trade results. score: dict sym -> array on self.dates."""
        syms = syms or self.syms; tot = 0; rr, xx = [], []; ok_real = (self.dates >= "2011-01-01") & (self.dates <= "2022-12-31")
        for s in syms:
            V, R, X, ml = self.trades(s, d, dte, G, real); ok = (score[s] >= q) & np.isfinite(R[:, 0]) & (ok_real if real else self.yr >= 1998); tot = tot + streams(V, R, X, np.where(np.isfinite(ml), ml, 1.), ok, cap) / (len(syms) * cap); rr.append(R[ok] / ml[ok, None]); xx.append(X[ok])
        return tot, np.vstack(rr), np.vstack(xx)

    def line(self, score, **k):
        """Sharpe: model 1998-2010, model 2011-22, real 2011-22 (four three-year blocks); real average, win rate, sessions held."""
        m, _, _ = self.ladder(score, real=False, **k); r, a, x = self.ladder(score, real=True, **k); y = self.yr; e = (y >= 1998) & (y <= 2010); l = y >= 2011; bl = [sr(r[(y >= b) & (y <= b + 2)]) for b in (2011, 2014, 2017, 2020)]; n = r.shape[1] if r.ndim > 1 else 1
        return pd.DataFrame({"model 98-10": sr(m[e]), "model 11-22": sr(m[l]), "REAL 11-22": sr(r[l]), "3-yr blocks": [" ".join(f"{b[i]:.2f}" for b in bl) for i in range(n)], "n": len(a), "win%": 100 * np.nanmean(a > 0, 0), "avg%": 100 * np.nanmean(a, 0), "held": np.nanmean(x, 0), "mean/yr%": 25200 * r[l].mean(0)}).round(2)


def scores(D, col, dates): return {s: g.set_index("date")[col].reindex(dates).fillna(-1).to_numpy() for s, g in D.groupby("sym")}


if __name__ == "__main__": P = real_panel(); print(P.groupby(["sym", "struct", "bucket"]).size().unstack().to_string())
