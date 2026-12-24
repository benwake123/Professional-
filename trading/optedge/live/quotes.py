"""Live market data from Yahoo (free; option quotes are 15 minutes behind during the day).

Everything is checked before it is used: a wrong number here would become a wrong trade.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..filter.history import BONDS, COLS, YAHOO, bars, load
from ..rules import SYMS
from .clock import ET, add_sessions

TICKERS = {**YAHOO, "SKEW": "^SKEW"}
LATE = timedelta(minutes=15)                                       # so old are Yahoo's option quotes during the day (measured on 24 December 2026); its ETF prices are current
NAME = {"SPX": "S&P 500", "NDX": "Nasdaq-100"}
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
history = load                                                     # the long history: (path, last finished session) -> table


class QuoteError(RuntimeError):
    """Market data is missing or looks wrong. The message is shown to the user as is."""


@dataclass
class Prices:
    """The last weeks of daily bars. The newest row is `session`; while the market is open it holds the latest prices."""
    table: pd.DataFrame                 # sym, date, open, high, low, close
    session: date
    asof: datetime                      # time of the newest ETF price
    warnings: list[str] = field(default_factory=list)

    def bar(self, sym: str) -> pd.Series: return self.table[self.table.sym == sym].iloc[-1]


@dataclass
class Chain:
    sym: str
    session: date
    spot: float
    asof: datetime
    table: pd.DataFrame                 # expiry, days, k, cp, bid, ask, mid, symbol
    listed: list[date]
    source: str = "Yahoo"
    live: bool = True                   # real bids and asks; False = rebuilt from the last trades: fine to look at, never to trade on


def _retry(fn, tries: int = 3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:           # network libraries raise many types; the last one is reported
            err = e; time.sleep(.6 * (i + 1))
    raise QuoteError(f"Yahoo did not answer ({type(err).__name__}). Trying again shortly.") from err


def _when(x) -> datetime:
    """Yahoo gives epoch seconds in one place and timestamps in another."""
    return pd.Timestamp(x).tz_convert(ET).to_pydatetime() if isinstance(x, pd.Timestamp) else datetime.fromtimestamp(int(x), ET)


def _bars(key: str, period: str, since: date, last: date) -> tuple[pd.DataFrame, float, datetime]:
    import yfinance as yf
    t = yf.Ticker(TICKERS[key]); d = bars(t.history(period=period, auto_adjust=False), key, since if key in YAHOO else last, last); m = t.history_metadata; return d, float(m["regularMarketPrice"]), _when(m["regularMarketTime"])


def _try(key: str, *what):
    """Like _bars, but patient, and without bond prices the show goes on."""
    try: return _retry(lambda: _bars(key, *what))
    except QuoteError:
        if key in BONDS: return None
        raise


def latest(session: date, since: date) -> Prices:
    """Daily bars from `since` to the newest price, for everything the filter reads."""
    gap = (session - since).days; last = add_sessions(session, -1); period = "1mo" if gap < 20 else "1y" if gap < 340 else "max"
    with ThreadPoolExecutor(len(TICKERS)) as ex: got = {k: v for k, v in zip(TICKERS, ex.map(lambda k: _try(k, period, since, last), TICKERS)) if v}
    return check({k: v[0] for k, v in got.items()}, {k: v[1:] for k, v in got.items()}, session)


def check(bars: dict[str, pd.DataFrame], last: dict[str, tuple[float, datetime]], session: date) -> Prices:
    """Put the newest price into the row of `session` and refuse anything stale or implausible."""
    day, warn, out = pd.Timestamp(session), [], []
    for s, d in bars.items():
        d = d[d.index <= day].copy(); px, ts = last[s]; new = ts.date() == session and np.isfinite(px) and px > 0
        if new:
            row = d.loc[day] if day in d.index else pd.Series(px, COLS); f = lambda v: v if np.isfinite(v) else px; o, h, l = f(row.open), f(row.high), f(row.low); d.loc[day] = [o, max(h, px, o), min(l, px, o), px]
        d = d.dropna(subset=["close"]).sort_index(); have = day in d.index
        if not have and s in (*SYMS, *NAME): raise QuoteError(f"No {NAME.get(s, s)} price for {session:%a %b %-d} yet. Trying again shortly.")
        if not have and s in ("VIX", "VXN", "VIX3M"):
            if len(d) == 0 or (day - d.index[-1]).days > 6: raise QuoteError(f"{s} has been missing for days, so the filter cannot be trusted.")
            warn.append(f"No {s} value for {session:%b %-d} yet, so the last one is used."); d.loc[day] = [d.close.iloc[-1]] * 4
        if have and new and s == "VIX" and (last["SPY"][1] - ts).total_seconds() > 2700 and last["SPY"][1].hour < 16: warn.append(f"The VIX value is from {ts:%-I:%M %p}, so it may be out of date.")
        if s in BONDS and (not have or len(d) < 2 or abs(np.log(d.close.iloc[-1] / d.close.iloc[-2])) > .10): warn.append(f"No usable {s} price for {session:%b %-d}, so the challenger does without the signals from bonds."); continue
        if s in (*SYMS, *NAME) and len(d) > 1 and abs(np.log(d.close.iloc[-1] / d.close.iloc[-2])) > .15: raise QuoteError(f"The {NAME.get(s, s)} price ({d.close.iloc[-1]:,.2f}) is more than 15% away from the previous close. Not trading on it.")
        out.append(d.rename_axis("date").reset_index().assign(sym=s))
    t = pd.concat(out, ignore_index=True)[["sym", "date", *COLS]]; g = {s: x.close.to_numpy() for s, x in t.groupby("sym")}
    for e, i in (("SPY", "SPX"), ("QQQ", "NDX")):
        if min(len(g[e]), len(g[i])) > 1 and abs(np.log(g[e][-1] / g[e][-2]) - np.log(g[i][-1] / g[i][-2])) > .015: raise QuoteError(f"{e} and the {NAME[i]} disagree about today's move, so one of the prices is wrong. Trying again shortly.")
    v, w = g["VIX"][-1], g["VIX3M"][-1]
    if not (5 < v < 150 and 5 < w < 150 and .5 < v / w < 2.5): raise QuoteError(f"VIX {v:.1f} and VIX3M {w:.1f} look wrong. Not trading on them.")
    return Prices(t, session, min(last[s][1] for s in SYMS), warn)


def chain(sym: str, session: date, choose) -> Chain:
    """Quotes for the expiries picked by `choose(listed)`."""
    import yfinance as yf
    listed = _retry(lambda: [date.fromisoformat(x) for x in yf.Ticker(sym).options]); want = sorted(set(choose(listed)))
    if not want: raise QuoteError(f"Yahoo lists no {sym} options with a usable expiry.")
    with ThreadPoolExecutor(6) as ex: got = list(ex.map(lambda e: _retry(lambda: yf.Ticker(sym).option_chain(e.isoformat())), want))
    raw = pd.concat([pd.DataFrame({"expiry": e, "days": (e - session).days, "k": d.strike.astype(float), "cp": cp, "bid": d.bid.astype(float), "ask": d.ask.astype(float), "symbol": d.contractSymbol, "last": d.lastPrice.astype(float), "traded": pd.to_datetime(d.lastTradeDate, utc=True).dt.tz_convert(ET).dt.date}) for e, o in zip(want, got) for cp, d in ((1, o.calls), (-1, o.puts))], ignore_index=True)
    u = got[0].underlying; spot, asof = float(u["regularMarketPrice"]), _when(u["regularMarketTime"])
    if blank(raw, spot): return Chain(sym, session, spot, asof, by_trades(raw, session), listed, "last trades", False)
    return Chain(sym, session, spot, asof, clean(raw), listed)


def blank(raw: pd.DataFrame, spot: float) -> bool:
    """After the close the bids and asks are taken away, contract by contract, those far from the price first. True when an expiry has lost many of the ones it trades: near the price, or the puts below it."""
    x = raw.k / spot - 1; lost = lambda d: d.empty or bool((d.ask.gt(0).groupby(d.expiry).mean() < .7).any()); return lost(raw[x.abs() < .04]) or lost(raw[(raw.cp < 0) & x.between(-.10, 0)])


def by_trades(raw: pd.DataFrame, session: date) -> pd.DataFrame:
    """The last price paid in this session with a typical spread around it."""
    t = raw[(raw.traded == session) & (raw["last"] > 0)].copy(); h = np.maximum(.01, .015 * t["last"]); t["bid"], t["ask"] = (t["last"] - h).clip(lower=0).round(3), (t["last"] + h).round(3); return clean(t)


def keep(c: Chain, path: Path) -> None:
    """Remember good quotes, so that the night can be spent on the closing ones."""
    path.parent.mkdir(parents=True, exist_ok=True); c.table.assign(session=c.session.isoformat(), spot=c.spot, at=c.asof.isoformat()).to_parquet(path)


def kept(sym: str, session: date, path: Path, need: set[date]) -> Chain | None:
    """The remembered quotes, if they are from this session and cover the expiries in `need`."""
    try: d = pd.read_parquet(path)
    except (OSError, ValueError): return None
    d["expiry"] = pd.to_datetime(d.expiry).dt.date; have = set(d.expiry)
    if d.empty or d.session.iloc[0] != session.isoformat() or not need <= have: return None
    return Chain(sym, session, float(d.spot.iloc[0]), datetime.fromisoformat(d["at"].iloc[0]), d.drop(columns=["session", "spot", "at"]), sorted(have), "Yahoo, saved at the close")


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Keep the quotes the backtest would have kept: a real ask, and never a crossed market."""
    d = d.loc[(d.ask > 0) & (d.bid >= 0) & (d.ask >= d.bid), ["expiry", "days", "k", "cp", "bid", "ask", "symbol"]].copy(); d["mid"] = .5 * (d.bid + d.ask); return d.sort_values(["expiry", "k", "cp"]).reset_index(drop=True)


def occ_symbol(root: str, expiry: date, cp: int, strike: float) -> str: return f"{root}{expiry:%y%m%d}{'C' if cp > 0 else 'P'}{round(strike * 1000):08d}"
