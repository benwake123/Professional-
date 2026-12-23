"""Bonds and gold: which simple effects does the ETF itself show? Total return, basis points, up to 2022 only. A first look before any option is priced."""
import sys, numpy as np, pandas as pd, io, requests
from pathlib import Path
pd.set_option("display.width", 230); f = Path("data/r3_assets.parquet")
if not f.exists():
    import yfinance as yf
    T = ["TLT", "IEF", "GLD", "SLV", "USO", "EEM", "FXI", "HYG", "UUP", "GC=F", "CL=F", "ZB=F", "ZN=F", "SI=F", "HG=F", "NG=F", "6E=F", "6J=F", "SPY", "QQQ", "IWM"]; d = yf.download(T, start="1990-01-01", auto_adjust=False, progress=False, group_by="ticker", threads=True); pd.concat([d[t].dropna(subset=["Close"]).rename(columns=lambda c: c.lower().replace(" ", "_")).assign(sym=t).reset_index().rename(columns={"Date": "date"}) for t in T]).to_parquet(f)
A = pd.read_parquet(f); A = A[A.date <= "2022-12-31"]; R = A.pivot(index="date", columns="sym", values="adj_close"); print({c: (str(R[c].first_valid_index().date()), int(R[c].notna().sum())) for c in R})
S = pd.DatetimeIndex(R.SPY.dropna().index); k = pd.Series(1, S).groupby([S.year, S.month]); first = (k.cumcount() + 1).to_numpy(); last = -(k.cumcount(ascending=False) + 1).to_numpy(); ER = (("02-10", 2002, 2010), ("11-16", 2011, 2016), ("17-22", 2017, 2022)); r = 1e4 * np.log(R.reindex(S)).diff()
print("\nTLT by trading day of the month (day -1 = last day), bp"); rows = {}
for nm, a, b in ER: m = (S.year >= a) & (S.year <= b); rows[nm + " from end"] = r.TLT[m].groupby(last[m]).mean().loc[-10:-1]; rows[nm + " from start"] = r.TLT[m].groupby(first[m]).mean().loc[1:10]
print(pd.DataFrame({k: v.to_numpy() for k, v in rows.items() if "end" in k}, index=range(-10, 0)).T.round(0).to_string()); print(pd.DataFrame({k: v.to_numpy() for k, v in rows.items() if "start" in k}, index=range(1, 11)).T.round(0).to_string())
def hold(sym, enter, leave):
    """Buy at the close `enter` sessions before the last one of the month (0 = last), sell at the close `leave` sessions before it (negative: into the next month)."""
    x = np.log(R[sym].reindex(S)); e = np.flatnonzero(last == -1); o = []
    for i in e:
        a, b = i - enter, i - leave
        if a >= 0 and b < len(S) and np.isfinite(x.iloc[a]) and np.isfinite(x.iloc[b]): o.append((S[i], 1e4 * (x.iloc[b] - x.iloc[a])))
    return pd.Series(dict(o))
print("\nbuy N sessions before month-end, sell at the last close: mean bp, t, by era"); out = []
for s in ("TLT", "IEF", "GLD", "SPY", "QQQ", "HYG", "EEM"):
    for n, l in ((10, 0), (7, 0), (5, 0), (4, 0), (3, 0), (5, -1), (0, -5), (0, -8)):
        h = hold(s, n, l); 
        if len(h) > 60: out.append((s, f"{n} before > {l if l >= 0 else str(-l) + ' after'}", len(h), h.mean(), h.mean() / h.std() * np.sqrt(len(h)), h.mean() / h.std() * 12 ** .5, *[h[(h.index.year >= a) & (h.index.year <= b)].mean() for _, a, b in ER], 100 * (h > 0).mean()))
print(pd.DataFrame(out, columns=["sym", "window", "n", "mean", "t", "Sharpe/yr", "02-10", "11-16", "17-22", "up%"]).round(1).to_string(index=False))
print("\ntrend: next 5 sessions when the price is above / below its average, bp"); out = []
for s in ("TLT", "GLD", "SLV", "USO", "EEM", "GC=F", "CL=F", "ZB=F", "6E=F", "6J=F", "HG=F", "SPY"):
    x = np.log(R[s].dropna()); fw = 1e4 * (x.shift(-5) - x)
    for n in (20, 50, 100, 200): up = x > x.rolling(n).mean(); g = lambda m: fw[m].mean(); out.append((s, n, g(up), g(~up), *[g(up & (x.index.year >= a) & (x.index.year <= b)) - g(~up & (x.index.year >= a) & (x.index.year <= b)) for _, a, b in ER], (g(up) - g(~up)) / (fw.std() * np.sqrt(5 / len(fw) * 4))))
print(pd.DataFrame(out, columns=["sym", "average", "above", "below", "gap 02-10", "gap 11-16", "gap 17-22", "t (gap)"]).round(1).to_string(index=False))
print("\nnight by weekday, bp (Mon>Tue ... Fri>Mon)"); g = S.to_series().diff().dt.days.to_numpy(); w = np.where(g >= 3, 4, S.dayofweek - 1)
print(pd.DataFrame({f"{s} {nm}": [r[s][(w == k) & (S.year >= a) & (S.year <= b)].mean() for k in range(5)] for s in ("TLT", "GLD", "SLV", "USO", "EEM") for nm, a, b in ER}, index=["Mon>Tue", "Tue>Wed", "Wed>Thu", "Thu>Fri", "Fri>Mon"]).T.round(1).to_string())
