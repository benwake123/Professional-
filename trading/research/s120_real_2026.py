"""Cross-check of the 2026 test with real SPY quotes. The free 2026 archive has four expiries a day with about 26 strikes each and never quotes the same contract twice, so trades cannot be
followed quote by quote. Instead each day's quotes give that day's real volatility surface, and every trade is valued on it: strike by delta at entry, the same contract at each later close.
`check` first does the same with 2021-2022, thinned out to four expiries, where the true quotes of every contract are known. Every day of the test counts; nothing is chosen here."""
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s119_final_tests import *
from optedge.backtest.costs import DELTA_EDGES, DTE_EDGES, modernize, spread_table
from optedge.data import chains
from optedge.data.chains import EPOCH, Chain, key
from optedge.pricing.black_scholes import implied_vol
from scipy.stats import norm
Q = .013; NEAR = (11, 31, 43, 60)


def chain_2026(folder="data/spy_2026_daily"):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{folder}/*.parquet"))], ignore_index=True); n = lambda s: ((pd.to_datetime(s).to_numpy().astype("datetime64[D]") - EPOCH).astype(np.int64)); c = {"d": n(d.date), "e": n(d.expiration), "k": d.strike.astype(float).to_numpy(), "cp": np.where(d.call_put.str.lower() == "call", 1, -1), "bid": d.bid.astype(np.float32).to_numpy(), "ask": d.ask.astype(np.float32).to_numpy(), "delta": d.delta.astype(np.float32).to_numpy()}
    ok = (c["ask"] > 0) & (c["bid"] >= 0) & (c["ask"] >= c["bid"]); c = {a: b[ok] for a, b in c.items()}; q = key(c["e"], c["k"], c["cp"]); o = np.lexsort((q, c["d"])); c = {a: b[o] for a, b in c.items()}; days, start = np.unique(c["d"], return_index=True); return Chain("SPY", days, np.append(start, len(o)), c, q[o])


class Surface:
    """Implied volatility of any strike and expiry on one day, from out-of-the-money mid quotes: straight lines in moneyness, total variance straight in time."""
    def __init__(self, ch, i, S, r, thin=False):
        q = ch.day_slice(i); c = {a: ch.c[a][q] for a in ("e", "k", "cp", "bid", "ask")}; self.S, self.r, self.s = S, r, []; dte = c["e"] - ch.days[i]; ex = np.unique(dte[(dte >= 5) & (dte <= 75)]); ex = sorted({int(ex[np.argmin(np.abs(ex - n))]) for n in NEAR}) if thin and len(ex) else ex
        for t in ex:
            m = (dte == t) & (c["bid"] > 0); T = t / 365; F = S * np.exp((r - Q) * T); k, cp, mid = c["k"][m], c["cp"][m], .5 * (c["bid"][m].astype(float) + c["ask"][m]); p = pd.DataFrame({"k": k, "cp": cp, "m": mid}).pivot_table(index="k", columns="cp", values="m").dropna()
            if len(p) >= 3 and {1, -1} <= set(p.columns): j = (p[1] - p[-1]).abs().nsmallest(3).index; f = np.median([x + np.exp(r * T) * (p.at[x, 1] - p.at[x, -1]) for x in j]); F = f if abs(f / S - 1) < .02 else F
            o = (cp > 0) == (k >= F); k, cp, mid = k[o], cp[o], mid[o]; iv = implied_vol(mid * np.exp(r * T), F, k, T, 0., 0., cp); g = np.isfinite(iv) & (iv > .03) & (iv < 3); k, iv = k[g], iv[g]
            if len(k) < 8: continue
            u = np.argsort(k); k, iv = k[u], iv[u]; atm = np.interp(0, np.log(k / F), iv); self.s.append((T, F / S, atm, np.log(k / F) / (atm * np.sqrt(T)), iv / atm))
    def iv(self, K, T):
        F = self.S * np.exp((self.r - Q) * T); t = np.array([x[0] for x in self.s]); v = np.array([x[2] ** 2 for x in self.s]) * t; atm = np.sqrt(np.interp(T, t, v) / T) if t[0] <= T <= t[-1] else self.s[0 if T < t[0] else -1][2]; x = np.log(K / F) / (atm * np.sqrt(T)); s = [np.interp(x, a[3], a[4]) for a in self.s]; return atm * np.interp(T, t, s), F
    def price(self, K, T, cp, table):
        if T <= 0: return max(cp * (self.S - K), 0.), 0., 0.
        iv, F = self.iv(K, T); s = iv * np.sqrt(T); d = (np.log(F / K) + s * s / 2) / s; mid = np.exp(-self.r * T) * cp * (F * norm.cdf(cp * d) - K * norm.cdf(cp * (d - s))); dl = norm.cdf(cp * d); i = min(np.searchsorted(DELTA_EDGES, dl, "right") - 1, len(DELTA_EDGES) - 2); j = min(max(np.searchsorted(DTE_EDGES, T * 365) - 1, 0), len(DTE_EDGES) - 2); return mid, min(.5 * max(table[i, j], .01 / 450) * self.S, .5 * mid), dl
    def strike(self, target, T, cp, table):
        lo, hi = self.S * .6, self.S * 1.4
        for _ in range(40): K = .5 * (lo + hi); up = (self.price(K, T, cp, table)[2] > target) == (cp > 0); lo, hi = (K, hi) if up else (lo, K)
        return K


def follow(ch, spot, rate, legs, expiry, days, H, thin=False):
    """Entry cash, maximum loss and P&L at each of the next H closes, per share, for a trade opened on each of `days`."""
    D = spot.index; table = spread_table("SPY"); S = {}; at = {d: i for i, d in enumerate(ch.dates)}; surf = lambda d: S.setdefault(d, Surface(ch, at[d], spot[d], rate[d], thin) if d in at else None); fee = .0005; out = []
    for d in days:
        s = surf(d); i = D.get_loc(d); e = expiry[d]; T = (e - d).days / 365
        if s is None or len(s.s) < 2: out.append((np.nan, np.nan, *[np.nan] * H)); continue
        K = [round(s.strike(t, T, cp, table)) for _, cp, t, _ in legs]; cash = 0.
        for (sd, cp, _, q), k in zip(legs, K): m, h, _ = s.price(k, T, cp, table); cash -= sd * q * (m + sd * h) + fee * q
        lo = min(sum(sd * q * max(cp * (x - k), 0) for (sd, cp, _, q), k in zip(legs, K)) for x in [0., *K]); row = []; settled = None
        for h in range(1, H + 1):
            if i + h >= len(D): row.append(np.nan); continue
            n = D[i + h]
            if settled is None and n >= e: settled = cash + sum(sd * q * max(cp * (spot[:e].iloc[-1] - k), 0) for (sd, cp, _, q), k in zip(legs, K))
            if settled is not None: row.append(settled); continue
            z = surf(n)
            if z is None or len(z.s) < 2: row.append(np.nan); continue
            v = 0.
            for (sd, cp, _, q), k in zip(legs, K): m, hs, _ = z.price(k, (e - n).days / 365, cp, table); v += sd * q * (m - sd * hs) - fee * q
            row.append(cash + v)
        out.append((cash, -(cash + lo), *row))
    A = pd.DataFrame(out, index=days, columns=["entry", "maxloss", *[f"pnl{h}" for h in range(1, H + 1)]]); p = A.columns[2:]; A[p] = A[p].bfill(axis=1); return A


def result(entry, ml, V, ex, call):
    u = ml if call else np.abs(entry); R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), np.array([ex[0]]), np.array([ex[1]]), np.array([ex[2]]), np.array([1]), 0., np.ones(1, int)); return np.maximum(R[:, 0], -1.02 * ml) / ml


BOTH = (("calls", CALL_LEG(20), 21, (.5, .6, 5), "call_20", "w3"), ("spreads", SPREAD_LEGS(10, 3), 7, (.9, 2., 10), "ps_10_3", "w1"))


def table(rows): return pd.DataFrame(rows).round(3).to_string(index=False)


if __name__ == "__main__":
    pd.set_option("display.width", 220); E = pd.read_parquet("data/etf_ohlc.parquet"); spot = E[E.sym == "SPY"].set_index("date").close; mode = sys.argv[1]; B = Book(until="2026-12-21" if mode == "2026" else "2022-12-31"); D = B.dates; T = B.T["SPY"]; rate = pd.Series(T.r, D); rows = []
    if mode == "check":
        P = pd.read_parquet("data/real_dry.parquet"); P = P[P.sym == "SPY"]; ch = chains.load("SPY", since="2021-01-01"); modernize(ch, spot, spread_table("SPY"))
        for nm, legs, dte, ex, k, bk in BOTH:
            q = P[(P.struct == k) & (P.bucket == bk) & (P.date >= "2021-01-04") & (P.date <= "2022-12-10")].drop_duplicates("date").set_index("date"); q = q[::3]; A = follow(ch, spot, rate, legs, {d: d + pd.Timedelta(days=int(n)) for d, n in q.dte.items()}, q.index, 10, True); a = result(q.entry.to_numpy(float), q.maxloss.to_numpy(float), q[PNL].to_numpy(float), ex, nm == "calls"); b = result(A.entry.to_numpy(), A.maxloss.to_numpy(), A.iloc[:, 2:].to_numpy(), ex, nm == "calls"); m = np.isfinite(a) & np.isfinite(b); rows.append({"2021-22, SPY": nm, "n": m.sum(), "true quotes avg %": 100 * a[m].mean(), "surface avg %": 100 * b[m].mean(), "true win %": 100 * (a[m] > 0).mean(), "surface win %": 100 * (b[m] > 0).mean(), "correlation": np.corrcoef(a[m], b[m])[0, 1], "price ratio": np.nanmedian(np.abs(A.entry / q.entry))})
        print(table(rows))
    else:
        ch = chain_2026(); f = pd.read_pickle("data/final_2026.pkl"); sc = pd.Series(f["score"]["SPY"], f["dates"]).reindex(D); days = D[(D >= "2026-01-02") & (D <= ch.dates[-1])]; ep = pd.Timestamp("1970-01-01"); keep, paths = {}, {}
        for nm, legs, dte, ex, _, _ in BOTH:
            exp = pd.Series(ep + pd.to_timedelta(T.expiry(dte), unit="D"), D); A = follow(ch, spot, rate, legs, exp, days, 10); paths[nm] = A; a = result(A.entry.to_numpy(), A.maxloss.to_numpy(), A.iloc[:, 2:].to_numpy(), ex, nm == "calls"); V, E4, M4, _, _ = T.paths(legs, dte, H=10); b = result(E4, M4, V[:, :, 3].astype(float), ex, nm == "calls")[D.get_indexer(days)]; on = ((sc >= .5) if nm == "calls" else (sc < .5))[days].to_numpy(); ok = np.isfinite(a) & np.isfinite(b); keep[nm] = pd.Series(a, days)
            for what, m in (("days the strategy traded", ok & on), ("every day", ok)): rows.append({"2026, SPY": nm, "on": what, "n": m.sum(), "real surface avg %": 100 * a[m].mean(), "model avg %": 100 * b[m].mean(), "real win %": 100 * (a[m] > 0).mean(), "model win %": 100 * (b[m] > 0).mean(), "correlation": np.corrcoef(a[m], b[m])[0, 1], "real/model price": np.nanmedian(np.abs(A.entry.to_numpy() / spot[days].to_numpy()) / np.abs(E4 / T.P[:, 3])[D.get_indexer(days)])})
        print(table(rows)); pd.to_pickle({"rows": rows, "ret": keep, "paths": paths}, "data/check_2026.pkl")
        # the same SPY account twice: every trade on real surfaces, and on model quotes (only days that have a surface)
        R = {("SPY", k, bk): paths[nm].assign(spot=spot[days]).reindex(D) for nm, _, _, _, k, bk in BOTH}; ok = np.isfinite(R["SPY", "call_20", "w3"].entry) & np.isfinite(R["SPY", "ps_10_3", "w1"].entry); s2 = {"SPY": np.where(ok, sc.to_numpy(), -1.)}
        for nm, real in (("real surfaces", True), ("model", False)):
            X, P = trades(B, s2, real, panel=R, first="2026-01-02", last="2026-12-21", syms=("SPY",)); m = (X.day1 < len(D)).to_numpy(); print(f"\nSPY alone, 2026, {nm}:"); print(report(B, X[m].reset_index(drop=True), P[m], "2026-01-02", "2026-12-21")[0].iloc[:, :11].to_string(index=False))
