"""The long daily history behind the filter, downloaded once and topped up before every decision.

Yahoo Finance: S&P 500, Nasdaq-100, VXN, SPY, QQQ, 13-week bill. CBOE: VIX, VIX3M and SKEW.
Kept in state/history.parquet on this computer; nothing is redistributed.
"""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .tape import History

YAHOO = {"SPX": "^GSPC", "NDX": "^NDX", "VIX": "^VIX", "VXN": "^VXN", "VIX3M": "^VIX3M", "SPY": "SPY", "QQQ": "QQQ", "RATE": "^IRX"}
COLS = ["open", "high", "low", "close"]
TERM = "2009-09-18"                # first day of the exchange's own VIX3M file. Yahoo has three more years, but the tested models never saw them
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def cboe(name: str) -> pd.DataFrame:
    r = requests.get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv", headers={"User-Agent": "Mozilla/5.0"}, timeout=20); r.raise_for_status(); d = pd.read_csv(io.StringIO(r.text)); one = d.get("CLOSE", d.get(name)); return pd.DataFrame({"sym": name, "date": pd.to_datetime(d["DATE"]), **{c: d.get(c.upper(), one).astype(float) for c in COLS}})


def official() -> list[pd.DataFrame]:
    """The exchange's own closes. Yahoo's copy of the VIX is wrong on a few days (on 2026-02-06 its feed froze at 20.4; the close was 17.8)."""
    with ThreadPoolExecutor(3) as ex: return list(ex.map(cboe, ("VIX", "VIX3M", "SKEW")))


def yahoo(period: str) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(list(YAHOO.values()), period=period, interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False); out = []
    for k, t in YAHOO.items():
        d = raw[t][["Open", "High", "Low", "Close"]].dropna(subset=["Close"]); d.columns = COLS; d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize(); out.append(d.rename_axis("date").reset_index().assign(sym=k))
    return pd.concat(out)[["sym", "date", *COLS]]


def merge(old: pd.DataFrame | None, *new: pd.DataFrame) -> pd.DataFrame:
    """Later tables win where dates overlap."""
    d = pd.concat([x for x in (old, *new) if x is not None and len(x)], ignore_index=True); return d.drop_duplicates(["sym", "date"], keep="last").sort_values(["sym", "date"]).reset_index(drop=True)


def download() -> pd.DataFrame:
    """Everything since 1985."""
    with ThreadPoolExecutor(2) as ex: y, c = ex.submit(yahoo, "max"), ex.submit(official); d = merge(y.result(), *c.result())
    return check(d[d.date >= "1985-10-01"].reset_index(drop=True))


def check(d: pd.DataFrame) -> pd.DataFrame:
    first = {"SPX": "1990-01-05", "NDX": "1990-01-05", "VIX": "1990-01-05", "SKEW": "1990-02-01", "SPY": "1993-02-05", "QQQ": "1999-03-20", "VXN": "2001-03-01", "VIX3M": "2010-01-05"}; g = d.groupby("sym").date.min()
    for s, x in first.items():
        if s not in g or g[s] > pd.Timestamp(x): raise ValueError(f"The history of {s} is missing or too short.")
    return d


def top_up(d: pd.DataFrame) -> pd.DataFrame:
    """Add everything since the last stored day (at least a month, so that late corrections are picked up)."""
    gap = (pd.Timestamp.now().normalize() - d.date.max()).days; new = [yahoo("1mo" if gap < 25 else "1y" if gap < 350 else "max")]
    try: new += official()
    except (requests.RequestException, KeyError, ValueError): pass                   # Yahoo's copy will do until the exchange answers again
    return merge(d, *new)


def load(path: Path, done) -> pd.DataFrame:
    """The history up to `done`, the last finished session: what is still moving is not history."""
    path = Path(path); d = pd.read_parquet(path) if path.exists() else None; d = download() if d is None or not len(d) else top_up(d); d = d[d.date <= pd.Timestamp(done)].reset_index(drop=True); path.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(path); return d


def pack(d: pd.DataFrame) -> History:
    """Long table -> History."""
    g = {s: x.set_index("date")[COLS].astype(float) for s, x in d.groupby("sym")}; c = lambda s: g[s].close
    return History({k: g[k] for k in ("SPX", "NDX", "VIX")}, pd.DataFrame({"vix": c("VIX"), "vix3m": c("VIX3M")[TERM:], "skew": c("SKEW")}), pd.DataFrame({"vxn": c("VXN")}), {k: g[k] for k in ("SPY", "QQQ")}, c("RATE").where(lambda x: (x > -1) & (x < 25)).ffill())
