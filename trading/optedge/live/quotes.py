"""Live market data.

Daily prices and option chains come from Yahoo (free, about 15 minutes behind during the day).
Everything is checked before it is used: a wrong number here would become a wrong trade.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from ..models.smiles import SLOTS
from .clock import ET

ETFS = ("SPY", "QQQ")
YAHOO = {"SPY": "SPY", "QQQ": "QQQ", "VIX": "^VIX", "VIX3M": "^VIX3M", "RATE": "^IRX"}
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


class QuoteError(RuntimeError):
    """Market data is missing or looks wrong. The message is shown to the user as is."""


@dataclass
class Daily:
    close: pd.DataFrame                 # one row per session, columns SPY QQQ VIX VIX3M, last row = `session`
    rate: float                         # 3-month Treasury rate, continuous
    session: date
    asof: datetime                      # time of the newest ETF price
    warnings: list[str] = field(default_factory=list)


@dataclass
class ChainSnapshot:
    sym: str
    session: date
    spot: float
    asof: datetime
    table: pd.DataFrame                 # expiry, dte, k, cp, bid, ask, oi, vol, symbol
    source: str = "Yahoo"


def _retry(fn, tries: int = 3):
    import time
    for i in range(tries):
        try:
            return fn()
        except Exception as e:           # network libraries raise many types; the last one is reported
            err = e
            time.sleep(.6 * (i + 1))
    raise QuoteError(f"Yahoo did not answer ({type(err).__name__}). Try again in a minute.") from err


def _when(x) -> datetime:
    """Yahoo gives epoch seconds in one place and timestamps in another."""
    return pd.Timestamp(x).tz_convert(ET).to_pydatetime() if isinstance(x, pd.Timestamp) else datetime.fromtimestamp(int(x), ET)


def last_trade(sym: str) -> tuple[float, datetime]:
    import yfinance as yf
    t = yf.Ticker(YAHOO.get(sym, sym))
    t.history(period="5d", auto_adjust=False)
    m = t.history_metadata
    return float(m["regularMarketPrice"]), _when(m["regularMarketTime"])


def daily(session: date) -> Daily:
    """Two years of closes ending with `session`; during the day the last row holds the latest price."""
    import yfinance as yf
    raw = _retry(lambda: yf.download(list(YAHOO.values()), period="2y", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False))
    C = pd.DataFrame({k: raw[t]["Close"] for k, t in YAHOO.items()}).sort_index()
    C.index = pd.DatetimeIndex(C.index).tz_localize(None).normalize()
    with ThreadPoolExecutor(4) as ex:
        last = dict(zip(("SPY", "QQQ", "VIX", "VIX3M"), ex.map(lambda s: _retry(lambda: last_trade(s)), ("SPY", "QQQ", "VIX", "VIX3M"))))
    return check_daily(C, last, session)


def check_daily(C: pd.DataFrame, last: dict, session: date) -> Daily:
    """Merge the newest prices into the daily table and refuse anything stale or implausible."""
    day, warn = pd.Timestamp(session), []
    for s, (px, ts) in last.items():
        if ts.date() == session and np.isfinite(px) and px > 0:
            C.loc[day, s] = px
    C = C.sort_index()
    C = C[C.index <= day]
    C = C[C.SPY.notna() | (C.index == day)]
    for s in ETFS:
        if day not in C.index or not np.isfinite(C.at[day, s]):
            raise QuoteError(f"No {s} price for {session:%a %b %-d} yet. Try again in a few minutes.")
        if abs(np.log(C[s].iloc[-1] / C[s].dropna().iloc[-2])) > .15:
            raise QuoteError(f"The {s} price ({C[s].iloc[-1]:.2f}) is more than 15% away from the previous close. Not trading on it.")
        if C[s].notna().sum() < 220:
            raise QuoteError(f"Not enough {s} price history to compute the 200-day average.")
    for s in ("VIX", "VIX3M"):
        if not np.isfinite(C.at[day, s]):
            warn.append(f"No {s} value for {session:%b %-d} yet; using the previous close.")
        if C[s].iloc[-4:].notna().sum() == 0:
            raise QuoteError(f"{s} has been missing for several days, so the market state cannot be computed.")
    v = C[["VIX", "VIX3M"]].ffill().iloc[-1]
    if not (5 < v.VIX < 150 and 5 < v.VIX3M < 150 and .5 < v.VIX / v.VIX3M < 2.2):
        raise QuoteError(f"VIX {v.VIX:.1f} and VIX3M {v.VIX3M:.1f} look wrong. Not trading on them.")
    r = C.RATE.dropna() if "RATE" in C else pd.Series(dtype=float)
    rate = float(np.log1p(r.iloc[-1] / 100)) if len(r) and 0 <= r.iloc[-1] < 20 else .04
    return Daily(C[["SPY", "QQQ", "VIX", "VIX3M"]], rate, session, min(last[s][1] for s in ETFS), warn)


def pick_expiries(available: list[date], session: date) -> dict[int, date]:
    """Expiry used for each maturity slot (the traded one is slot 2: 11-20 days, nearest 14)."""
    out = {}
    for i, (target, lo, hi) in enumerate(SLOTS):
        c = sorted(e for e in available if lo <= (e - session).days <= hi)
        if c:
            out[i] = min(c, key=lambda e: abs((e - session).days - target))
    return out


def yahoo_chain(sym: str, session: date, also: set[date] = frozenset()) -> ChainSnapshot:
    """The expiries the model needs, plus `also`: the expiries of trades that are still open."""
    import yfinance as yf
    t = yf.Ticker(sym)
    exps = _retry(lambda: [date.fromisoformat(x) for x in t.options])
    want = sorted(set(pick_expiries(exps, session).values()) | (set(also) & set(exps)))
    if not want:
        raise QuoteError(f"Yahoo lists no {sym} options with a usable expiry.")
    with ThreadPoolExecutor(5) as ex:
        got = list(ex.map(lambda e: _retry(lambda: yf.Ticker(sym).option_chain(e.isoformat())), want))
    parts = []
    for e, o in zip(want, got):
        for cp, d in ((1, o.calls), (-1, o.puts)):
            parts.append(pd.DataFrame({"expiry": e, "dte": (e - session).days, "k": d.strike.astype(float), "cp": cp, "bid": d.bid.astype(float), "ask": d.ask.astype(float),
                                       "oi": d.openInterest.fillna(0).astype(int), "vol": d.volume.fillna(0).astype(int), "symbol": d.contractSymbol}))
    u = got[0].underlying
    return ChainSnapshot(sym, session, float(u["regularMarketPrice"]), _when(u["regularMarketTime"]), clean(pd.concat(parts, ignore_index=True)))


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Keep the quotes the backtest would have kept: a real ask, and never a crossed market."""
    d = d[(d.ask > 0) & (d.bid >= 0) & (d.ask >= d.bid)].copy()
    d["mid"] = .5 * (d.bid + d.ask)
    return d.sort_values(["expiry", "k", "cp"]).reset_index(drop=True)


def occ_symbol(root: str, expiry: date, cp: int, strike: float) -> str:
    return f"{root}{expiry:%y%m%d}{'C' if cp > 0 else 'P'}{round(strike * 1000):08d}"
