"""A second income stream next to the calls: small put spreads, with their own filter, and what the mix does. Exits at the close. Model 1998-2010, REAL quotes 2011-2022."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from callgate import *; import s109_gate_variants as g
pd.set_option("display.width", 250); L = lambda *a: [(x[0], x[1], x[2] / 100, 1) for x in a]; FIVE = ("gbm", "gbm_small", "trees", "ridge", "logit")
PS = {"put spread 10/3": L((-1, -1, 10), (1, -1, 3)), "put spread 15/5": L((-1, -1, 15), (1, -1, 5)), "put spread 25/10": L((-1, -1, 25), (1, -1, 10)), "put spread 35/10": L((-1, -1, 35), (1, -1, 10))}


class Spreads:
    def __init__(self, B): self.B = B; P = pd.read_parquet("data/real_shapes.parquet"); self.R = {k: q.drop_duplicates("date").set_index("date").reindex(B.dates) for k, q in P.groupby(["sym", "struct", "bucket"])}; self._m = {}
    def trades(self, s, nm, dte, G, real):
        G = np.atleast_2d(np.array(G, float)); one = np.ones(len(G), int); B = self.B
        if real: p = self.R[s, nm, "w1" if dte < 11 else "w2"]; C = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = np.nan_to_num(np.abs(p.entry.to_numpy(float))); Z = np.repeat(C[:, :, None], 4, 2).astype(np.float32); slip = 0.
        else:
            if (s, nm, dte) not in self._m: self._m[s, nm, dte] = B.T[s].paths(PS[nm], dte)
            Z, E, ml, _, _ = self._m[s, nm, dte]; C = Z[:, :, 3].astype(float); u = np.nan_to_num(E); slip = .1
        R, X = barriers(Z, u, G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), slip, one); return C, R.astype(float), X.astype(np.int64), ml
    def ladder(self, ok, nm, dte, G, real, cap=5):
        """ok: dict sym -> weightless boolean array."""
        B = self.B; tot = 0; rr = []; okr = (B.dates >= "2011-01-01") & (B.dates <= "2022-12-31")
        for s in B.syms: C, R, X, ml = self.trades(s, nm, dte, G, real); k = ok[s] & np.isfinite(R[:, 0]) & (okr if real else B.yr >= 1998); tot = tot + streams(C, R, X, np.where(np.isfinite(ml), ml, 1.), k, cap) / (len(B.syms) * cap); rr.append(R[k] / ml[k, None])
        return tot, np.vstack(rr)


if __name__ == "__main__":
    t0 = time.time(); B = Book(); Q = Spreads(B); W, ID, keep = pd.read_pickle("data/walk_final.pkl"); T, P, D = g.data(); yr = B.yr; old, new, z = (yr >= 1998) & (yr <= 2010), yr >= 2011, yr >= 1998; sc = keep["call7", "five", 3]
    call = lambda real: sum(B.ladder(sc, d=30, dte=14, G=(.5, .6, 5, 1, 1), q=c, real=real)[0][:, 0] for c in (.5, .67, .8)) / 3
    c = np.where(new, call(True), call(False)); tgt = {}
    for nm in ("put spread 10/3", "put spread 25/10"):
        col = "ps_" + nm[-4:].strip().replace("/", "_"); D[col] = np.nan
        for s in B.syms: C, R, X, ml = Q.trades(s, nm, 7, (.9, INF, 5, 1), False); D.loc[D.sym == s, col] = pd.Series(R[:, 0] / ml, B.dates).reindex(D.date[D.sym == s]).to_numpy()
        cols = [k for k in g.COLS(D) if not k.startswith("ps_")]; tgt[nm] = scores(D.assign(s=g.percentile(g.walk(D, col, FIVE, cols=cols, years=range(1994, 2023)), 2)), "s", B.dates)
    print(f"{time.time() - t0:.0f}s"); st_ = {s: lab.features(s, B.ohlc, B.cb).state.reindex(B.dates).to_numpy() for s in B.syms}; every = {s: np.ones(len(B.dates), bool) for s in B.syms}; rows = []
    sel = {"always": every, "up only": {s: st_[s] == "up" for s in B.syms}, "not down": {s: st_[s] != "down" for s in B.syms}, "own filter >=.33": {s: tgt["put spread 10/3"][s] >= .33 for s in B.syms}, "own filter >=.5": {s: tgt["put spread 10/3"][s] >= .5 for s in B.syms}, "call filter <.5": {s: (sc[s] < .5) & (sc[s] >= 0) for s in B.syms}, "call filter >=.5": {s: sc[s] >= .5 for s in B.syms}}
    def w(x, m): return sr(x[m, None])[0]
    for nm in PS:
        for dte, ex in ((7, (.9, INF, 5, 1)), (7, (.5, INF, 5, 1)), (14, (.75, INF, 10, 1))):
            for k, ok in sel.items():
                m, r = Q.ladder(ok, nm, dte, ex, False), Q.ladder(ok, nm, dte, ex, True); p = np.where(new, r[0][:, 0], m[0][:, 0]); a, b = c / c[old].std(), p / p[old].std(); best = max(np.arange(0, 3.01, .25), key=lambda u: w(a + u * b, old)); mix = a + best * b
                rows.append((nm, dte, ex[0], k, w(m[0][:, 0], old), w(m[0][:, 0], new), w(p, new), 100 * np.nanmean(r[1] > 0), 100 * np.nanmean(r[1]), 25200 * p[new].mean(), 100 * p[z].min(), np.corrcoef(c[z], p[z])[0, 1], best, w(mix, old), w(mix, new), w(mix, z)))
    A = pd.DataFrame(rows, columns=["shape", "dte", "target", "when", "old", "model new", "REAL new", "win%", "avg%", "mean/yr% full", "worst day%", "corr calls", "weight", "mix old", "mix REAL new", "mix all"]); print(f"calls alone: old {w(c, old):.2f}, REAL new {w(c, new):.2f}, all {w(c, z):.2f}"); print(A.round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
