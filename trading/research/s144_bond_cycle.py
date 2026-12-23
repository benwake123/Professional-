"""The monthly cycle of Treasury bonds before TLT existed: 10- and 30-year yields from FRED since 1962/1977. Change in yield times duration, basis points of price. Also: is it tied to stocks, and does it survive without the few biggest months? Nothing after 2022."""
import io, numpy as np, pandas as pd, requests
from pathlib import Path
pd.set_option("display.width", 220); f = Path("data/r3_yields.parquet")
if not f.exists():
    g = lambda k: pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": k, "cosd": "1960-01-01"}, timeout=60).text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].astype(float).rename(k); pd.concat([g(k) for k in ("DGS10", "DGS30", "DGS20", "DGS5")], axis=1).rename_axis("date").to_parquet(f)
Y = pd.read_parquet(f)[:"2022-12-31"]
def dur(y, n): y = y / 100; return (1 - (1 + y / 2) ** (-2 * n)) / y                       # modified duration of a par bond
def windows(p, enter, leave):
    """p: log price per session. Buy at the close `enter` sessions before the last of the month, sell `leave` before (negative = after)."""
    S = p.index; last = np.flatnonzero(np.r_[S.month[1:] != S.month[:-1], False]); a, b = last - enter, last - leave; k = (a >= 0) & (b < len(S)); return pd.Series(1e4 * (p.to_numpy()[b[k]] - p.to_numpy()[a[k]]), S[last[k]])
if __name__ == "__main__":
    E = [("1962-79", 1962, 1979), ("1980-89", 1980, 1989), ("1990-01", 1990, 2001), ("2002-10", 2002, 2010), ("2011-16", 2011, 2016), ("2017-22", 2017, 2022)]; rows = []
    for k, n in (("DGS10", 10), ("DGS30", 30)):
        y = Y[k].dropna(); r = -dur(y.shift(), n) * y.diff() / 100 + y.shift() / 100 / 252; p = r.fillna(0).cumsum(); gap = y.index.to_series().diff().dt.days
        for nm, a, b in (("last 3", 3, 0), ("last 5", 5, 0), ("last 10", 10, 0), ("first 5", 0, -5), ("first 8", 0, -8), ("day 9 to -11", -8, None)):
            if b is None: continue
            h = windows(p, a, b); h = h[h.index.map(lambda t: abs(t.year - t.year) == 0)]; o = {"yield": k, "window": nm, "n": len(h), "mean": h.mean(), "t": h.mean() / h.std() * np.sqrt(len(h)), "median": h.median(), "up%": 100 * (h > 0).mean()}
            for en, c, d in E: q = h[(h.index.year >= c) & (h.index.year <= d)]; o[en] = q.mean() if len(q) > 20 else np.nan
            rows.append(o)
    print("price change of 10- and 30-year Treasuries around month-end, bp, coupon included"); print(pd.DataFrame(rows).round(1).to_string(index=False))
    A = pd.read_parquet("data/r3_assets.parquet"); A = A[A.date <= "2022-12-31"].pivot(index="date", columns="sym", values="adj_close"); x = np.log(A[["TLT", "SPY", "QQQ"]].dropna()); o = []
    for nm, a, b in (("last 5", 5, 0), ("last 10", 10, 0), ("first 8", 0, -8)): t, s = windows(x.TLT, a, b), windows(x.SPY, a, b); trim = np.sort(t.to_numpy())[5:-5]; o.append((nm, len(t), t.mean(), trim.mean(), np.corrcoef(t, s)[0, 1], t[s < s.quantile(.2)].mean(), t[s > s.quantile(.8)].mean(), t.std()))
    print("\nTLT 2002-2022"); print(pd.DataFrame(o, columns=["window", "n", "mean bp", "without 5 best and 5 worst", "correlation with SPY", "when SPY fell most", "when SPY rose most", "sd"]).round(2).to_string(index=False))
