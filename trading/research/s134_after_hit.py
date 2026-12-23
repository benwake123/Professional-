"""Why does a resting take-profit order lose so much? What the index and the option do between the moment the order would fill and the close, next to a control: all other minutes with the same time left."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s133_intraday import *; from s133_intraday import _call
from numba import njit
@njit
def first_hits(day, cost, K, bid, iv, S, T, gap, M, beta, L, H):
    out = []
    for i in range(len(day)):
        if not np.isfinite(cost[i]): continue
        for h in range(1, H + 1):
            d = day[i] + h
            if d >= len(M) or not np.isfinite(bid[i, h]): break
            if bid[i, h - 1] >= L * cost[i] or bid[i, h - 1] <= .4 * cost[i]: break
            if not np.isfinite(M[d, 0]) or not np.isfinite(iv[i, h - 1]): continue
            w0 = 1 - AHEAD / max(gap[i, h], 1.); xh = math.log(S[i, h] / S[i, h - 1]); dv = iv[i, h] - iv[i, h - 1] - beta * xh; got = False
            for j in range(390):
                f = (j + 1) / 390; x = math.log(M[d, j] / S[i, h - 1]); v = max(iv[i, h - 1] + (w0 + (1 - w0) * f) * dv + beta * x, .02); p = _call(M[d, j], K[i], T[i, h] + AHEAD / 365 * (1 - f), v)
                if p >= L * cost[i]: out.append((i, h, j, p / cost[i], bid[i, h] / cost[i], 1e4 * math.log(M[d, 389] / M[d, j]), 1e4 * x, 1e4 * xh, v, iv[i, h])); got = True; break
            if got: break
    return out
if __name__ == "__main__":
    pd.set_option("display.width", 220); B = Book(); P = panels(dates=B.dates); D = B.dates
    for s in ("SPY", "QQQ"):
        a, V, cost = prepare(B, P[s, "call_20", "w3"], s); m = (D.year >= 2011) & np.isfinite(cost); idx = np.flatnonzero(m); ar = {k: (a[k][idx] if k not in ("M", "beta") else a[k]) for k in a}
        h = pd.DataFrame(first_hits(*[ar[k] for k in ("day", "cost", "K", "bid", "iv", "S", "T", "gap", "M")], ar["beta"], 1.5, 5), columns=["i", "h", "minute", "bid/cost at hit", "bid/cost at close", "index hit>close bp", "index prev close>hit bp", "index prev close>close bp", "iv at hit", "iv at close"]); h["when"] = pd.cut(h.minute, [-1, 0, 30, 120, 240, 390], labels=["9:31", "to 10:00", "to 11:30", "to 13:30", "to 16:00"]); h["day"] = ar["day"][h.i] + h.h
        print(s, len(h), "hits on", h.day.nunique(), "different days"); print(h.groupby("when", observed=True)[["bid/cost at hit", "bid/cost at close", "index hit>close bp", "index prev close>hit bp", "iv at hit", "iv at close"]].agg("mean").assign(n=h.groupby("when", observed=True).size()).round(3).to_string()); u = h.groupby("day")["index hit>close bp"].mean(); print("index from hit to close, one value a day: mean", u.mean().round(1), "bp, se", (u.std() / np.sqrt(len(u))).round(1), "| median", u.median().round(1), "| all", h[["bid/cost at hit", "bid/cost at close", "iv at hit", "iv at close"]].mean().round(3).to_dict())
        up = pd.Series(1e4 * np.log(a["M"][:, 389] / a["M"][:, 60]), D); g = pd.Series(1e4 * np.log(a["M"][:, 60] / pd.Series(a["M"][:, 389]).ffill().shift(1).to_numpy()), D); ok = up.notna() & g.notna() & (D.year >= 2011); print("index 10:31 to close by the move since yesterday's close, bp:", up[ok].groupby(pd.qcut(g[ok], [0, .1, .3, .7, .9, 1])).agg(["mean", "sem"]).round(1).T.to_dict("list"))
