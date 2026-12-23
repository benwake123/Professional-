"""The steady decay of volatility funds. Rebuilds the daily return of the 30-day VIX futures position that VXX holds (first and second month, rolled a bit every day) from CBOE settlement prices,
and asks how much it loses, when, and what puts on it would have earned. Development years only: 2007-2022."""
import glob, sys, numpy as np, pandas as pd; from pathlib import Path; from scipy.stats import norm
sys.path.insert(0, "research"); pd.set_option("display.width", 230); F = Path("data/r3_vxx.parquet")
def third(y, m): f = pd.Timestamp(y, m, 1); return f + pd.Timedelta(days=(4 - f.dayofweek) % 7 + 14)
def expiry(y, m): return third(y + (m == 12), m % 12 + 1) - pd.Timedelta(days=30)
def futures():
    out = {}
    for p in sorted(glob.glob("data/vix_futures/old/*.csv")):
        s = Path(p).stem; m = "FGHJKMNQUVXZ".index(s[2]) + 1; e = expiry(2000 + int(s[:2]), m); x = pd.read_csv(p, skiprows=0 if "Trade Date" in open(p).readline() else 1, usecols=lambda c: c in ("Trade Date", "Settle"))
        out[e] = pd.Series(pd.to_numeric(x.Settle, errors="coerce").to_numpy(), pd.to_datetime(x["Trade Date"], errors="coerce"))
    for p in sorted(glob.glob("data/vix_futures/new/*.csv")):
        d = pd.Timestamp(Path(p).stem); e = min(out, key=lambda k: abs((k - d).days)) if out and min(abs((k - d).days) for k in out) < 6 else expiry(d.year, d.month); x = pd.read_csv(p); v = pd.Series(x.Settle.to_numpy(float), pd.to_datetime(x["Trade Date"])); v = v[v > 0]; out[e] = v if e not in out else v.combine_first(out[e][~out[e].index.duplicated()].where(lambda q: q > 0).dropna())
    Z = pd.DataFrame({k: v[~v.index.duplicated()] for k, v in out.items()}).sort_index(); Z = Z.where(Z > 0); old = Z.index < "2007-04-02"; Z.loc[old] = Z.loc[old].where(Z.loc[old] < 100, Z.loc[old] / 10); return Z[sorted(Z.columns)]
def build():
    if not F.exists():
        Z = futures(); D = Z.index[(Z.index >= "2006-01-01") & (Z.notna().sum(axis=1) >= 2)]; ex = np.array(Z.columns); r, slope, f1, f2 = [], [], [], []
        for a, b in zip(D[:-1], D[1:]):
            k = np.searchsorted(ex, np.datetime64(a), "right"); prev = ex[k - 1] if k else ex[0] - np.timedelta64(30, "D"); days = np.busday_count(np.datetime64(prev, "D"), np.datetime64(ex[k], "D")); left = np.busday_count(np.datetime64(a, "D"), np.datetime64(ex[k], "D")); w = np.clip((left - 1) / days, 0, 1); x, y = Z.at[a, ex[k]], Z.at[a, ex[k + 1]]; X, Y = Z.at[b, ex[k]], Z.at[b, ex[k + 1]]
            if not np.isfinite(X): w, X, x = 0., 1., 1.
            v = w * x + (1 - w) * y; r.append((w * X + (1 - w) * Y) / v - 1); slope.append(y / x - 1); f1.append(x); f2.append(y)
        pd.DataFrame({"r": r, "slope": slope, "f1": f1, "f2": f2}, D[1:]).to_parquet(F)
    return pd.read_parquet(F)
if __name__ == "__main__":
    V = build(); print(V.describe().round(4).to_string()); y = V.r.groupby(V.index.year); print((100 * ((1 + V.r).groupby(V.index.year).prod() - 1)).round(0).to_dict()); print("volatility by year:", (100 * y.std() * 252 ** .5).round(0).to_dict())
    A = pd.read_parquet("data/r3_assets.parquet"); spy = A[A.sym == "SPY"].set_index("date").adj_close.pct_change(); x = pd.concat([V.r, spy.rename("spy"), V.slope.shift().rename("s")], axis=1).dropna()["2007-04":"2022-12-30"]
    for nm, m in (("all days", x.s > -9), ("futures curve rising (last night)", x.s > 0), ("rising more than 5%", x.s > .05), ("falling", x.s <= 0)):
        q = x[m]; b = np.polyfit(q.spy, q.r, 1); u = q.r - np.polyval(b, q.spy); print(f"{nm:36s} n={len(q):5d} mean {1e4 * q.r.mean():+.0f} bp a day, vol {100 * q.r.std() * 252 ** .5:.0f}%, short Sharpe {-q.r.mean() / q.r.std() * 252 ** .5:.2f}, beta to SPY {b[0]:.1f}, left after SPY {1e4 * b[1]:+.0f} bp (t {b[1] / (u.std() / len(q) ** .5):.1f}); SPY Sharpe there {q.spy.mean() / q.spy.std() * 252 ** .5:.2f}")
        for a, z in ((2007, 2012), (2013, 2017), (2018, 2022)): w = q[(q.index.year >= a) & (q.index.year <= z)]; b = np.polyfit(w.spy, w.r, 1); u = w.r - np.polyval(b, w.spy); print(f"      {a}-{z}: short Sharpe {-w.r.mean() / w.r.std() * 252 ** .5:.2f}, left after SPY {1e4 * b[1]:+.0f} bp (t {b[1] / (u.std() / len(w) ** .5):.1f}), SPY Sharpe {w.spy.mean() / w.spy.std() * 252 ** .5:.2f}")
