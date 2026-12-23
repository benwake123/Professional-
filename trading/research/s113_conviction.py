"""Bet more when the filter is surer? Ladders for several score cut-offs are added up (a day above three cut-offs gets three units).
Also: rank the prediction against the last 3 years, the last 8 years, or all history (an absolute view: stress periods then get more trades, quiet ones fewer)."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from callgate import *; import s109_gate_variants as g
pd.set_option("display.width", 250)
if __name__ == "__main__":
    t0 = time.time(); B = Book(); T, P, D = g.data(); yr = B.yr; old, new = (yr >= 1998) & (yr <= 2010), yr >= 2011; rows = []; keep = {}
    W = {"call": g.walk(D, "call14", ("gbm", "gbm_small", "trees", "ridge", "logit"), years=range(1994, 2023)), "call7": g.walk(D, "call", ("gbm", "gbm_small", "trees", "ridge", "logit"), years=range(1994, 2023))}; print(f"walk-forward {time.time() - t0:.0f}s")
    def rank(P, n): r = (lambda s: s.rolling(504 * n, min_periods=900).rank(pct=True)) if n < 50 else (lambda s: s.expanding(900).rank(pct=True)); return r(pd.concat([r(P[c]) for c in P], axis=1).mean(axis=1))
    pick = {"v1 mix": ["gbm", "ridge", "logit"], "five": ["gbm", "gbm_small", "trees", "ridge", "logit"]}
    for tgt in W:
        for mix, cols in pick.items():
            for n in (3, 8, 99):
                sc = scores(D.assign(s=rank(W[tgt][cols], n)), "s", B.dates); keep[tgt, mix, n] = sc
                for nm, cuts in (("flat >=.5", (.5,)), ("flat >=.67", (.67,)), ("flat >=.8", (.8,)), ("steps .5/.67/.8", (.5, .67, .8)), ("steps .5/.7/.8/.9", (.5, .7, .8, .9))):
                    L = [(B.ladder(sc, d=30, dte=14, G=(.5, .6, 5, 1, 1), q=c), B.ladder(sc, d=30, dte=14, G=(.5, .6, 5, 1, 1), q=c, real=True)) for c in cuts]; m = sum(a[0][:, 0] for a, _ in L) / len(L); r = sum(b[0][:, 0] for _, b in L) / len(L); z = np.where(new, r, m)[yr >= 1998]; f = .5 * sr(z[:, None])[0] / (z.std() * np.sqrt(252)); e = np.cumprod(np.maximum(1 + f * z, .01)); w = lambda x, a, b: sr(x[(yr >= a) & (yr <= b), None])[0]
                    rows.append((tgt, mix, n, nm, w(m, 1998, 2010), w(m, 1998, 2003), w(m, 2004, 2010), w(m, 2011, 2022), w(r, 2011, 2022), w(r, 2011, 2016), w(r, 2017, 2022), sr(z[:, None])[0], 100 * f, 100 * (e[-1] ** (252 / len(z)) - 1), 100 * (e / np.maximum.accumulate(e) - 1).min()))
    A = pd.DataFrame(rows, columns=["target", "models", "rank years", "sizing", "model 98-10", "98-03", "04-10", "model 11-22", "REAL 11-22", "R 11-16", "R 17-22", "all (real from 2011)", "half-Kelly premium %", "CAGR", "max fall"]); print(A.round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s"); pd.to_pickle((W, D[["date", "sym"]], keep), "data/walk_final.pkl")
