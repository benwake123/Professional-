"""How TLT and GLD options are priced relative to their volatility index: level, slope and spread. January and February 2026 only (calibration, no returns)."""
import numpy as np, pandas as pd, io, requests
from chains26 import load; from s133_intraday import _iv
from scipy.stats import norm
from pathlib import Path
pd.set_option("display.width", 220)
def vol_index(k):
    p = Path(f"data/r3_{k}.parquet")
    if not p.exists():
        if k in ("GVZ", "OVX"): d = pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": k + "CLS", "cosd": "2000-01-01"}, timeout=60).text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].astype(float)
        else: d = pd.read_csv(io.StringIO(requests.get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{k}_History.csv", headers={"User-Agent": "Mozilla/5.0"}, timeout=60).text), index_col=0); d.index = pd.to_datetime(d.index); d = d.iloc[:, -1].astype(float)
        d.rename(k).rename_axis("date").to_frame().to_parquet(p)
    return pd.read_parquet(p)[k]
def surface(sym, idx):
    Q = load(sym); Q = Q[(Q.bid > 0) & (Q.ask > Q.bid) & (Q.dte >= 3) & (Q.cp * (Q.k / Q.spot - 1) > -.01)].copy(); Q["mid"] = .5 * (Q.bid + Q.ask); Q["iv"] = [_iv(m if c == 1 else m + s - k, s, k, t / 365) for m, s, k, t, c in zip(Q.mid, Q.spot, Q.k, Q.dte, Q.cp)]; Q = Q[(Q.iv > .03) & (Q.iv < 2)]; Q["vi"] = vol_index(idx).reindex(Q.date, method="ffill").to_numpy() / 100; Q["z"] = np.log(Q.k / Q.spot) / (Q.vi * np.sqrt(Q.dte / 365)); d = np.log(Q.spot / Q.k) / (Q.iv * np.sqrt(Q.dte / 365)) + .5 * Q.iv * np.sqrt(Q.dte / 365); Q["delta"] = np.where(Q.cp == 1, norm.cdf(d), norm.cdf(d) - 1); Q["ratio"] = Q.iv / Q.vi; Q["spr"] = Q.ask - Q.bid; return Q
if __name__ == "__main__":
    for s, i in (("TLT", "VXTLT"), ("GLD", "GVZ")):
        Q = surface(s, i); Q["days"] = pd.cut(Q.dte, [2, 5, 9, 16, 24, 38, 70]); Q["zb"] = pd.cut(Q.z, [-3, -1.75, -1.25, -.75, -.25, .25, .75, 1.25, 1.75, 3]); print(f"\n{s}: {Q.date.nunique()} evenings, {Q.date.min().date()} to {Q.date.max().date()}, index {100 * Q.vi.min():.1f} to {100 * Q.vi.max():.1f}, price {Q.spot.min():.1f} to {Q.spot.max():.1f}"); print("implied volatility / index, by strike in standard deviations"); print(Q.pivot_table(index="days", columns="zb", values="ratio", aggfunc="median", observed=True).round(3).to_string())
        c = Q[Q.cp == 1].copy(); c["db"] = pd.cut(c.delta, [.07, .15, .25, .35, .45, .55]); print("calls: spread in dollars, and as % of the price"); print(pd.concat([c.pivot_table(index="days", columns="db", values="spr", aggfunc="median", observed=True).round(3), (100 * c.assign(p=c.spr / c.mid).pivot_table(index="days", columns="db", values="p", aggfunc="median", observed=True)).round(1)], axis=1).to_string())
