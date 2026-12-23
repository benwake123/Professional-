"""The long daily history behind the filter, downloaded once and topped up before every decision.

Yahoo Finance: S&P 500, Nasdaq-100, VXN, SPY, QQQ, 13-week bill, and the Treasury bond ETFs IEF and TLT with their dividends. CBOE: VIX, VIX3M and SKEW.
Kept in state/history.parquet on this computer; nothing is redistributed.
"""
from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..live.clock import is_session
from .tape import History

YAHOO = {"SPX": "^GSPC", "NDX": "^NDX", "VIX": "^VIX", "VXN": "^VXN", "VIX3M": "^VIX3M", "SPY": "SPY", "QQQ": "QQQ", "RATE": "^IRX", "IEF": "IEF", "TLT": "TLT"}
BONDS = ("IEF", "TLT")             # adjusted for dividends. Only the challenger needs them, so the filter never waits for them
COLS = ["open", "high", "low", "close"]
TERM = "2009-09-18"                # first day of the exchange's own VIX3M file. Yahoo has three more years, but the tested models never saw them
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def cboe(name: str) -> pd.DataFrame:
    r = requests.get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv", headers={"User-Agent": "Mozilla/5.0"}, timeout=20); r.raise_for_status(); d = pd.read_csv(io.StringIO(r.text)); one = d.get("CLOSE", d.get(name)); return pd.DataFrame({"sym": name, "date": pd.to_datetime(d["DATE"]), **{c: d.get(c.upper(), one).astype(float) for c in COLS}})


def official() -> list[pd.DataFrame]:
    """The exchange's own closes. Yahoo's copy of the VIX is wrong on a few days (on 2026-02-06 its feed froze at 20.4; the close was 17.8)."""
    with ThreadPoolExecutor(3) as ex: return list(ex.map(cboe, ("VIX", "VIX3M", "SKEW")))


def yahoo(period: str, last: date, keys=tuple(YAHOO)) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download([YAHOO[k] for k in keys], period=period, interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False); out = []
    for k in keys: out.append(bars(raw[YAHOO[k]], k, last - timedelta(28), last).rename_axis("date").reset_index().assign(sym=k))
    return pd.concat(out)[["sym", "date", *COLS]]


def bars(d: pd.DataFrame, key: str, since: date, last: date) -> pd.DataFrame:
    """Yahoo's daily bars with our column names, without holes between `since` and the finished session `last`; the bond ETFs adjusted for dividends."""
    o = d[["Open", "High", "Low", "Close", "Adj Close"]].set_axis([*COLS, "adj"], axis=1); o.index = pd.DatetimeIndex(o.index).tz_localize(None).normalize(); o = mend(o[o.close.notna() | (o.index > pd.Timestamp(last))], key, since, last); return o[COLS].mul((o.adj / o.close).bfill().fillna(1.), axis=0) if key in BONDS else o[COLS]


_HALF: dict[str, tuple[float, pd.DataFrame]] = {}        # half-hour bars by ticker, kept for ten minutes


def mend(o: pd.DataFrame, key: str, since: date, last: date) -> pd.DataFrame:
    """Now and then Yahoo loses a finished day for some hours (on 2026-12-23 it was the day before, for every ticker), and the filter would take two days for one.
    Such days are rebuilt from the half-hour bars, whose last price is typically within 0.02% of the official close."""
    days = [last - timedelta(i) for i in range((last - since).days)]; gone = [d for d in map(pd.Timestamp, days) if is_session(d.date()) and d not in o.index and len(o) and d > o.index[0]]
    if not gone: return o
    if key not in _HALF or time.monotonic() - _HALF[key][0] > 600: _HALF[key] = time.monotonic(), half_hours(key)
    q = _HALF[key][1]
    if not len(q): return o
    x = q.groupby(pd.DatetimeIndex(q.index).tz_localize(None).normalize()).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).set_axis(COLS, axis=1); return pd.concat([o, x[x.index.isin(gone)]]).sort_index()


def half_hours(key: str) -> pd.DataFrame:
    import yfinance as yf
    try: return yf.Ticker(YAHOO[key]).history(period="1mo", interval="30m", auto_adjust=False).dropna(subset=["Close"])
    except Exception: return pd.DataFrame()                                          # then the hole stays, and the page says so


def merge(old: pd.DataFrame | None, *new: pd.DataFrame) -> pd.DataFrame:
    """Later tables win where dates overlap."""
    d = pd.concat([x for x in (old, *new) if x is not None and len(x)], ignore_index=True); return d.drop_duplicates(["sym", "date"], keep="last").sort_values(["sym", "date"]).reset_index(drop=True)


def link(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Every dividend changes all earlier adjusted prices. Brings the bond rows of `new` to the level of `old` on the last day that both have, so that the two can be joined."""
    new = new.copy()
    for s in BONDS:
        a, b = (x[x.sym == s].set_index("date").close for x in (new, old)); both = a.index.intersection(b.index)
        if len(both): new.loc[new.sym == s, COLS] *= b[both[-1]] / a[both[-1]]
    return new


def download(last: date) -> pd.DataFrame:
    """Everything since 1985."""
    with ThreadPoolExecutor(2) as ex: y, c = ex.submit(yahoo, "max", last), ex.submit(official); d = merge(y.result(), *c.result())
    return check(d[d.date >= "1985-10-01"].reset_index(drop=True))


def check(d: pd.DataFrame) -> pd.DataFrame:
    first = {"SPX": "1990-01-05", "NDX": "1990-01-05", "VIX": "1990-01-05", "SKEW": "1990-02-01", "SPY": "1993-02-05", "QQQ": "1999-03-20", "VXN": "2001-03-01", "VIX3M": "2010-01-05"}; g = d.groupby("sym").date.min()
    for s, x in first.items():
        if s not in g or g[s] > pd.Timestamp(x): raise ValueError(f"The history of {s} is missing or too short.")
    return d


def top_up(d: pd.DataFrame, last: date) -> pd.DataFrame:
    """Add everything since the last stored day (at least a month, so that late corrections are picked up)."""
    gap = (pd.Timestamp.now().normalize() - d.date.max()).days; new = [yahoo("1mo" if gap < 25 else "1y" if gap < 350 else "max", last, [k for k in YAHOO if k not in BONDS])]
    try: new.append(yahoo("max", last, BONDS))                                              # always in full, because dividends change the past
    except Exception: logging.getLogger(__name__).warning("no bond prices")
    try: new += official()
    except (requests.RequestException, KeyError, ValueError): pass                   # Yahoo's copy will do until the exchange answers again
    return merge(d, *new)


def load(path: Path, done) -> pd.DataFrame:
    """The history up to `done`, the last finished session: what is still moving is not history."""
    path = Path(path); d = pd.read_parquet(path) if path.exists() else None; last = pd.Timestamp(done).date(); d = download(last) if d is None or not len(d) else top_up(d, last); d = d[d.date <= pd.Timestamp(done)].reset_index(drop=True); path.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(path); return d


def pack(d: pd.DataFrame) -> History:
    """Long table -> History."""
    g = {s: x.set_index("date")[COLS].astype(float) for s, x in d.groupby("sym")}; c = lambda s: g[s].close
    return History({k: g[k] for k in ("SPX", "NDX", "VIX")}, pd.DataFrame({"vix": c("VIX"), "vix3m": c("VIX3M")[TERM:], "skew": c("SKEW")}), pd.DataFrame({"vxn": c("VXN")}), {k: g[k] for k in ("SPY", "QQQ")}, c("RATE").where(lambda x: (x > -1) & (x < 25)).ffill())
