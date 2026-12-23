"""Round three, idea 2: leave the take-profit order in the market all day instead of checking once at the close.
Real quotes 2011-2022 pin the option at every close. In between, the bid follows the one-minute index price: Black-Scholes with the volatility implied by the bid itself, moving from one
close to the next with time and with the index (slope measured on daily data). A resting order counts as filled when the modelled bid is 1% of the price beyond it, and gets its own price, never better,
except at the open, where it gets the opening bid."""
import sys, time, math, numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, "research")
from v2 import *; from minutes import minutes; from s97_sleeves import streams, sr
AHEAD = .7                                                  # calendar days of time value an opening quote still has over a closing one (s103)


@njit(cache=True)
def _call(S, K, T, v):
    if T <= 0: return max(S - K, 0.)
    a = v * math.sqrt(T); d = math.log(S / K) / a + .5 * a; return .5 * (S * math.erfc(-d / 1.4142135623730951) - K * math.erfc(-(d - a) / 1.4142135623730951))
@njit(cache=True)
def _iv(p, S, K, T):
    if T <= 0 or not p > max(S - K, 0.) + 1e-6: return .01
    a, b = .01, 4.
    for _ in range(50):
        m = .5 * (a + b)
        if _call(S, K, T, m) > p: b = m
        else: a = m
    return .5 * (a + b)
@njit(parallel=True, cache=True)
def vols(bid, S, K, T):
    out = np.full(bid.shape, np.nan)
    for i in prange(bid.shape[0]):
        for h in range(bid.shape[1]):
            if np.isfinite(bid[i, h]) and np.isfinite(S[i, h]): out[i, h] = _iv(bid[i, h], S[i, h], K[i], T[i, h])
    return out
@njit(parallel=True, cache=True)
def run(day, cost, K, bid, iv, S, T, gap, M, beta, rules, H):
    """rules rows: all-day target, close target, close stop, all-day stop, sessions. Returns result per share, session of exit and how it ended (1 all-day target, 2 close target, 3 stop, 4 time)."""
    n, m = len(day), len(rules); R = np.full((n, m), np.nan); X = np.zeros((n, m), np.int64); W = np.zeros((n, m), np.int8)
    for i in prange(n):
        if not np.isfinite(cost[i]): continue
        for r in range(m):
            tg, tc, sc_, si, last = rules[r]; last = int(last)
            for h in range(1, min(last, H) + 1):
                b = bid[i, h]; d = day[i] + h
                if not np.isfinite(b): break
                if d < len(M) and np.isfinite(M[d, 0]) and np.isfinite(iv[i, h - 1]) and (tg < 90 or si < 90):
                    w0 = 1 - AHEAD / max(gap[i, h], 1.); xh = math.log(S[i, h] / S[i, h - 1]); dv = iv[i, h] - iv[i, h - 1] - beta * xh; hit = False
                    for j in range(390):
                        f = (j + 1) / 390; x = math.log(M[d, j] / S[i, h - 1]); v = max(iv[i, h - 1] + (w0 + (1 - w0) * f) * dv + beta * x, .02); p = _call(M[d, j], K[i], T[i, h] + AHEAD / 365 * (1 - f), v)
                        if p <= (1 - si) * cost[i]: R[i, r] = (p if j == 0 else (1 - si) * cost[i] * .99) - cost[i]; X[i, r] = h; W[i, r] = 3; hit = True; break
                        if p >= (1 + tg) * cost[i] * 1.01: R[i, r] = (p / 1.01 if j == 0 else (1 + tg) * cost[i]) - cost[i]; X[i, r] = h; W[i, r] = 1; hit = True; break
                    if hit: break
                if b >= (1 + tc) * cost[i]: R[i, r] = b - cost[i]; X[i, r] = h; W[i, r] = 2; break
                if b <= (1 - sc_) * cost[i]: R[i, r] = b - cost[i]; X[i, r] = h; W[i, r] = 3; break
                if h == last: R[i, r] = b - cost[i]; X[i, r] = h; W[i, r] = 4
    return R, X, W


def prepare(B, panel, s, until="2022-12-31", H=10):
    D = B.dates; n = len(D); p = panel; V = p[PNL].to_numpy(float); cost = p.maxloss.to_numpy(float); half = cost - p.mid0.to_numpy(float); K = p.k1.to_numpy(float); etf = pd.read_parquet("data/bars.parquet").query("sym==@s").set_index("date").close.reindex(D).to_numpy()
    day = np.arange(n); j = np.minimum(day[:, None] + np.arange(H + 1), n - 1); S = etf[j]; S[:, 0] = p.spot.to_numpy(float); el = (D.to_numpy()[j] - D.to_numpy()[:, None]).astype("timedelta64[D]").astype(float); T = np.maximum(p.dte.to_numpy(float)[:, None] - el, 0) / 365; gap = np.c_[np.ones(n), np.diff(el, axis=1)]
    bid = np.c_[np.maximum(p.mid0.to_numpy(float) - half, .005), V + cost[:, None]]; bid[day[:, None] + np.arange(H + 1) >= n] = np.nan; iv = vols(bid, S, K, T)
    md, mc = minutes(s, until); M = pd.DataFrame(mc, md).reindex(D).to_numpy(); x = np.log(S[:, 1:6] / S[:, :5]).ravel(); y = np.diff(iv[:, :6], axis=1).ravel(); near = (np.abs(np.log(S[:, 1:6] / K[:, None])) < .06).ravel(); k = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < .05) & (np.abs(y) < .1) & near; beta = np.polyfit(x[k], y[k], 1)[0]
    return dict(day=day, cost=cost, K=K, bid=bid, iv=iv, S=S, T=T, gap=gap, M=M, beta=beta), V, cost
INF = 99.
RULES = {"close +50 (now)": (INF, .5, .6, INF, 5), "all-day +25": (.25, INF, .6, INF, 5), "all-day +35": (.35, INF, .6, INF, 5), "all-day +50": (.5, INF, .6, INF, 5), "all-day +75": (.75, INF, .6, INF, 5), "all-day +100": (1., INF, .6, INF, 5), "all-day +150": (1.5, INF, .6, INF, 5),
         "all-day 75, close 50": (.75, .5, .6, INF, 5), "all-day 100, close 50": (1., .5, .6, INF, 5), "all-day 150, close 50": (1.5, .5, .6, INF, 5), "all-day 200, close 50": (2., .5, .6, INF, 5), "all-day 100, close 25": (1., .25, .6, INF, 5), "close 50, all-day stop 60": (INF, .5, INF, .6, 5), "all-day 50 and stop 60": (.5, INF, INF, .6, 5), "close +100": (INF, 1., .6, INF, 5)}


if __name__ == "__main__":
    pd.set_option("display.width", 250); t0 = time.time(); B = Book(); sc, _ = pd.read_pickle("data/score_final.pkl"); P = panels(dates=B.dates); D = B.dates; yr = D.year.to_numpy(); G = np.array(list(RULES.values()), float); tot = {k: 0 for k in ("all days", "strategy days")}; pool = {k: [] for k in tot}; how = {k: [] for k in tot}
    for s in ("SPY", "QQQ"):
        a, V, cost = prepare(B, P[s, "call_20", "w3"], s); print(s, "slope of the option's own volatility on the index:", round(a["beta"], 2), f"{time.time() - t0:.0f}s"); R, X, W = run(*[a[k] for k in ("day", "cost", "K", "bid", "iv", "S", "T", "gap", "M")], a["beta"], G, 10)
        for k in tot: ok = (yr >= 2011) & (D <= "2022-12-23") & np.isfinite(R).all(1) & ((sc[s] >= .5) if k == "strategy days" else True); tot[k] = tot[k] + streams(V, R, X, np.where(np.isfinite(cost), cost, 1.), ok, 5) / 10; pool[k].append((R[ok] / cost[ok, None], X[ok], yr[ok])); how[k].append(W[ok])
    for k in tot:
        r, x, y = (np.concatenate([q[j] for q in pool[k]]) for j in range(3)); w = np.concatenate(how[k]); L = yr >= 2011; first = (yr >= 2011) & (yr <= 2016); A = pd.DataFrame({"rule": list(RULES), "avg%": 100 * r.mean(0), "win%": 100 * (r > 0).mean(0), "avg win": [100 * r[r[:, j] > 0, j].mean() for j in range(len(G))], "avg loss": [100 * r[r[:, j] <= 0, j].mean() for j in range(len(G))], "held": x.mean(0), "avg/session": 100 * r.mean(0) / x.mean(0), "11-16": 100 * r[y <= 2016].mean(0), "17-22": 100 * r[y > 2016].mean(0), "Sharpe": sr(tot[k][L]), "SR 11-16": sr(tot[k][first]), "SR 17-22": sr(tot[k][yr >= 2017]), "mean/yr": 25200 * tot[k][L].mean(0), "target%": 100 * (w == 1).mean(0)})
        print(f"\n20-delta calls, {k}, {len(r)} trades"); print(A.round(2).to_string(index=False))
    print(f"{time.time() - t0:.0f}s")
