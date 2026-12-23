"""One-minute SPY and QQQ prices of the regular session, 2010-2025, from the free index bars of histdata.com, scaled so that the last bar of each day equals the ETF's real close."""
import io, sys, zipfile, glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
PAIR = {"SPY": "SPXUSD", "QQQ": "NSXUSD"}


def _one(f):
    z = zipfile.ZipFile(f); n = [x for x in z.namelist() if x.endswith(".csv")][0]; d = pd.read_csv(io.BytesIO(z.read(n)), sep=";", header=None, usecols=[0, 4], names=["t", "o", "h", "l", "c", "v"])
    t = pd.to_datetime(d.t, format="%Y%m%d %H%M%S")                # New York clock time all year. The site says "EST without daylight saving", but only this matches the ETF's opening prices in summer
    m = t.dt.hour * 60 + t.dt.minute - 570; k = (m >= 0) & (m < 390); d = pd.DataFrame({"date": t.dt.normalize()[k], "m": m[k], "c": d.c[k]}).drop_duplicates(["date", "m"]); return d.pivot(index="date", columns="m", values="c").reindex(columns=range(390))


def minutes(sym, until="2022-12-31"):
    """(dates, array[days, 390]): price at the end of each minute, 9:31 to 16:00. Days with fewer than 300 bars are NaN."""
    p = Path(f"data/minute/{sym}.npz")
    if not p.exists():
        with ProcessPoolExecutor(6) as ex: d = pd.concat(ex.map(_one, sorted(glob.glob(f"data/minute/{PAIR[sym]}_*.zip")))).sort_index()
        d = d[~d.index.duplicated()]; ok = d.notna().sum(axis=1) >= 300; d = d.ffill(axis=1).bfill(axis=1).where(ok, axis=0); np.savez_compressed(p, d=d.index.to_numpy().astype("datetime64[D]"), c=d.to_numpy(np.float32))
    z = np.load(p); D = pd.DatetimeIndex(z["d"]); k = D <= until; c = z["c"][k].astype(float); D = D[k]; px = pd.read_parquet("data/bars.parquet").query("sym==@sym").set_index("date").close.reindex(D).to_numpy()
    return D, c * (px / c[:, -1])[:, None]


if __name__ == "__main__":
    b = pd.read_parquet("data/bars.parquet")
    for s in ("SPY", "QQQ"):
        D, c = minutes(s); o = b.query("sym==@s").set_index("date").reindex(D); ok = np.isfinite(c[:, 0]); e = 1e4 * (c[:, 0] / o.open.to_numpy() - 1)[ok]; h = 1e4 * (np.nanmax(c, 1) / o.high.to_numpy() - 1)[ok]; l = 1e4 * (np.nanmin(c, 1) / o.low.to_numpy() - 1)[ok]; print(s, D[0].date(), D[-1].date(), len(D), "days, usable", ok.sum(), "| open vs ETF, bp: median", np.median(e).round(1), "10-90%", np.percentile(e, [10, 90]).round(1), "| high", np.percentile(h, [10, 50, 90]).round(1), "| low", np.percentile(l, [10, 50, 90]).round(1)); y = pd.Series(ok, D); print(y.groupby(y.index.year).sum().to_dict())
