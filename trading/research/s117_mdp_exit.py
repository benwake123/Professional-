"""Exit of the calls as a Markov decision process: state = (sessions held, value / premium, today's score), action = sell or keep. Solved by backward induction on model trades of 1997-2010,
then used unchanged on real quotes 2011-2022, against the fixed +50% / -60% / 5-session rule. Also with more risk aversion (log utility)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *
B = Book(); sc, d = pd.read_pickle("data/score_final.pkl"); R = panels(dates=B.dates); yr = B.yr; old, new = (yr >= 1997) & (yr <= 2010), (yr >= 2011) & (yr <= 2022); HH = 10
def data(real):
    X = []
    for s in B.syms:
        if real: p = R[s, "call_20", "w3"]; V = p[PNL].to_numpy(float)[:, :HH]; ml = p.maxloss.to_numpy(float)
        else: V4, E, ml, _, _ = B.T[s].paths(CALL_LEG(20), 21, H=HH); V = V4[:, :, 3].astype(float)
        ok = (sc[s] >= .5) & np.isfinite(ml) & np.isfinite(V[:, 0]) & (new if real else old); i = np.flatnonzero(ok); S = np.array([[sc[s][min(j + h + 1, len(sc[s]) - 1)] for h in range(HH)] for j in i]); X.append((i, V[i] / ml[i, None], S, V, ml, s))
    return X
VB = np.array([-1.01, -.8, -.6, -.4, -.2, 0, .2, .4, .6, .9, 1.4, 99]); SB = np.array([-2, .5, .8, 1.1])
def cell(x, B): return np.clip(np.digitize(np.nan_to_num(x, nan=-1.), B) - 1, 0, len(B) - 2)
def solve(X, util, hmax):
    v, s = np.vstack([x[1] for x in X])[:, :hmax], np.vstack([x[2] for x in X])[:, :hmax]; k = np.isfinite(v).all(1); v, s = v[k], s[k]; pol = np.ones((hmax, len(VB) - 1, len(SB) - 1), bool); J = util(v[:, -1])
    for h in range(hmax - 2, -1, -1):
        a, b = cell(v[:, h], VB), cell(s[:, h], SB); now = util(v[:, h]); new_J = J.copy()
        for i in range(len(VB) - 1):
            m0 = a == i; base = (J[m0] - now[m0]).mean() if m0.sum() > 20 else 0.
            for j in range(len(SB) - 1): m = m0 & (b == j); n = m.sum(); gain = ((J[m] - now[m]).sum() + 60 * base) / (n + 60) if n else base; pol[h, i, j] = gain <= 0
        sell = pol[h, a, b]; J = np.where(sell, now, J)
    return pol
def apply(X, pol, real):
    tot = 0; r_, h_ = [], []
    for i, v, s, V, ml, sym in X:
        H = pol.shape[0]; n = len(V); Rr = np.full((n, 1), np.nan); Xx = np.zeros((n, 1), np.int64)
        for k, j in enumerate(i):
            for h in range(H):
                if h == H - 1 or not np.isfinite(v[k, h + 1]) or pol[h, cell(v[k, h], VB), cell(s[k, h], SB)]: Rr[j, 0] = V[j, h]; Xx[j, 0] = h + 1; break
        ok = np.zeros(n, bool); ok[i] = True; tot = tot + streams(V, Rr, Xx, np.where(np.isfinite(ml), ml, 1.), ok, 5)[:, 0] / 10; r_.append(Rr[i, 0] / ml[i]); h_.append(Xx[i, 0])
    return tot, np.concatenate(r_), np.concatenate(h_)
O, N = data(False), data(True); fixed = lambda real: B.ladder(sc, d=20, dte=21, G=(.5, .6, 5, 1, 1), q=.5) if not real else None
def rule(X, tp, sl, hmax): pol = np.zeros((hmax, len(VB) - 1, len(SB) - 1), bool); return pol
def fixed_rule(X, tp=.5, sl=.6, tm=5):
    tot = 0; r_, h_ = [], []
    for i, v, s, V, ml, sym in X: G = np.array([[tp, sl, tm, 1, 1]], float); r, x = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(ml), G[:, 0], G[:, 1], G[:, 2].astype(int), G[:, 3].astype(int), 0., np.ones(1, int)); ok = np.zeros(len(V), bool); ok[i] = True; tot = tot + streams(V, r.astype(float), x.astype(np.int64), np.where(np.isfinite(ml), ml, 1.), ok, 5)[:, 0] / 10; r_.append(r[i, 0] / ml[i]); h_.append(x[i, 0])
    return tot, np.concatenate(r_), np.concatenate(h_)
say = lambda nm, o, n: print(f"{nm:46} old {sr(o[0][old, None])[0]:.2f} | REAL new {sr(n[0][new, None])[0]:.2f}  win {100 * np.nanmean(n[1] > 0):.0f}%  avg {100 * np.nanmean(n[1]):+.1f}%  held {n[2].mean():.1f}")
say("fixed +50/-60, 5 sessions", fixed_rule(O), fixed_rule(N))
for nm, u in (("mean", lambda v: v), ("risk-averse, k=1", lambda v: v - .5 * v ** 2), ("log, 20% stake", lambda v: np.log1p(.2 * np.maximum(v, -1)) / .2), ("log, 60% stake", lambda v: np.log1p(.6 * np.maximum(v, -1)) / .6)):
    for hm in (5, 8, 10): pol = solve(O, u, hm); say(f"MDP {nm}, up to {hm} sessions", apply(O, pol, False), apply(N, pol, True))
    if nm.startswith("log, 60"): print("sell map (rows: value bucket, columns: sessions held 1..; middle score):\n" + pd.DataFrame(solve(O, u, 8)[:, :, 1].T.astype(int), [f"{100 * VB[i]:.0f}..{100 * VB[i + 1]:.0f}%" for i in range(len(VB) - 1)]).to_string())
