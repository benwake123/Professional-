"""Daily market history turned into (1) model prices for any option on any day since 1990 and (2) the numbers the filter looks at.

Research and the live system both call these functions, so what trades is what was tested.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest.fast import KNOTS, VIX_AT_HIGH, VIX_AT_LOW, Tape
from ..features.regime import FRESH_MAX, classify
from ..live.clock import is_session

INDEX = {"SPY": "SPX", "QQQ": "NDX", "IWM": "RUT"}
SMILE = Path(__file__).with_name("smile.json")
FIT_END = "2022"                                                   # nothing in the price model has seen later data


@dataclass
class History:
    """One row per session. Index and VIX tables: open, low, high, close."""
    ohlc: dict[str, pd.DataFrame]          # SPX, NDX (RUT), VIX
    vol: pd.DataFrame                      # vix, vix3m, skew: CBOE closes
    vxn: pd.DataFrame                      # vxn (rvx)
    etf: dict[str, pd.DataFrame]           # SPY, QQQ (IWM)
    rate: pd.Series                        # 3-month bill, percent

    def until(self, day) -> "History":
        c = lambda d: d[:day]; return History({k: c(v) for k, v in self.ohlc.items()}, c(self.vol), c(self.vxn), {k: c(v) for k, v in self.etf.items()}, c(self.rate))


# ---------------------------------------------------------------- volatility

@lru_cache(maxsize=1)
def smile() -> dict:
    return json.loads(SMILE.read_text())


def log_vol(h: History) -> dict[str, pd.Series]:
    """Log volatility index per ETF. The Nasdaq index starts in 2001; before that it follows the VIX and the two indices' own volatility."""
    vix = h.vol.vix.dropna(); d = h.vxn.where((h.vxn > 5) & (h.vxn < 150)); lv = {"SPY": np.log(vix)}; rs = np.log(h.ohlc["SPX"].close).diff().rolling(63).std()
    for s, c in (("QQQ", "vxn"), ("IWM", "rvx")):
        if INDEX[s] not in h.ohlc or c not in d: continue
        px = h.ohlc[INDEX[s]].close; rr = np.log(np.log(px).diff().rolling(63).std() / rs.reindex(px.index)); q = pd.concat([np.log(d[c] / vix), rr], axis=1, keys=["y", "x"]).dropna(); b = np.polyfit(q.x[:FIT_END], q.y[:FIT_END], 1) if len(q) > 500 else (.5, .2)
        lv[s] = np.log(d[c].reindex(px.index).fillna(np.exp(b[1] + b[0] * rr) * vix.reindex(px.index)))
    return lv


def vol_gap(close, lv): r = np.log(close).diff(); return (.5 * np.log((r ** 2).ewm(span=10, min_periods=10).mean() * 252) + np.log(100) - lv.reindex(close.index)).clip(-2, 1.5)
def before(lv): return lv.shift().rolling(5, min_periods=3).mean()
def skew10(vol, idx): return ((vol["skew"].dropna().rolling(10, min_periods=1).mean().reindex(idx, method="ffill") - 120) / 10).clip(-2, 4).fillna(0.)
def trend(close): l = np.log(close); return ((l - np.log(close.rolling(200, min_periods=60).mean())) / (l.diff().rolling(63).std() * np.sqrt(200))).clip(-2.5, 2.5).fillna(0.)


def coefficients(sym: str) -> np.ndarray:
    """Smile coefficients in the layout of backtest/fast.py. IWM borrows the S&P's."""
    d = smile()[sym if sym in smile() else "SPY"]; pin = np.zeros((3, 17)); pin[:, :len(KNOTS)] = d["pin"]; return np.vstack([np.array(d["coef"]), [d["m"], d["s"], 0., 0., d["q"]] + [0.] * 12, pin])


def true_opens(o: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Index opening prints are stale (S&P 500 'opens' equal the last close until 2006), which would hide every overnight gap from a stop order.
    Use the ETF's own open, low and high relative to its close; before the ETF existed assume half of the day's move happened overnight."""
    k = e[["open", "low", "high"]].div(e.close, axis=0).reindex(o.index); o = o.copy(); pc = o.close.shift(); has = k.open.notna(); half = pc * np.sqrt(o.close / pc)
    for c in ("low", "high"): o[c] = np.where(has, o.close * k[c], o[c])
    o["open"] = np.where(has, o.close * k.open, half.fillna(o.open)); o["low"] = o[["open", "low", "close"]].min(axis=1); o["high"] = o[["open", "high", "close"]].max(axis=1); return o[["open", "low", "high", "close"]]


def tapes(h: History, spreads: dict[str, np.ndarray], start="1990-01-02", syms=("SPY", "QQQ")) -> dict[str, Tape]:
    vix = h.vol.vix.dropna(); lv = log_vol(h); ma = np.log(vix.rolling(63).mean()); rate = np.log1p(h.rate.astype(float) / 100); V = h.ohlc["VIX"]; out = {}
    for s in syms:
        o = h.ohlc[INDEX[s]]; o = true_opens(o[o.index >= start], h.etf[s]); D = o.index; v = np.log(vix.reindex(D)); off = pd.DataFrame({"open": np.log(V.open), "low": np.log(V.high), "high": np.log(V.low), "close": np.log(V.close)}).reindex(D); off = off.sub(off.close, axis=0).clip(-.6, .6).fillna(0.); off["high"] *= VIX_AT_HIGH; off["low"] *= VIX_AT_LOW; base = lv[s].reindex(D); px = h.ohlc[INDEX[s]].close
        out[s] = Tape(s, D, o.to_numpy(float), off.add(base, axis=0).to_numpy(), off.add(v - ma.reindex(D), axis=0).to_numpy(), vol_gap(px, lv[s]).reindex(D).to_numpy(), before(lv[s]).reindex(D).to_numpy(), skew10(h.vol, D).to_numpy(), trend(px).reindex(D).to_numpy(), rate.reindex(D, method="ffill").fillna(0).to_numpy(), coefficients(s), spreads[s])
    return out


# ---------------------------------------------------------------- what the filter sees

def still_to_come(index: pd.DatetimeIndex) -> np.ndarray:
    """Sessions of the newest month that are not in the data yet (the exchange calendar is known in advance), so 'days left in the month' is right on the last row too."""
    last = index[-1]; end = last + pd.offsets.MonthEnd(0); n = sum(is_session(d.date()) for d in pd.date_range(last + pd.Timedelta(days=1), end)); return np.where((index.year == last.year) & (index.month == last.month), n, 0)


def features(sym: str, h: History) -> pd.DataFrame:
    """Everything known at the close that a rule or a model may use."""
    o = h.ohlc[INDEX[sym]]; c, l = o.close, np.log(o.close); r = l.diff(); sd = r.rolling(63).std(); rg = (o.high - o.low).replace(0, np.nan); v = h.vol.vix.reindex(c.index).ffill(limit=3); R = classify(c, h.vol.vix, h.vol.vix3m, FRESH_MAX); F = pd.DataFrame({"state": R.state, "trend": R.trend / (sd * np.sqrt(200)), "stress_days": R.stress_days, "term": R.term}, index=c.index)
    for k in (1, 2, 3, 5, 10, 21, 63, 126, 252): F[f"z{k}"] = l.diff(k) / (sd * np.sqrt(k))
    up, dn = r.clip(lower=0), (-r).clip(lower=0); ew = lambda s, n: s.ewm(alpha=1 / n, min_periods=n).mean()
    for n in (2, 5, 14): F[f"rsi{n}"] = 100 * ew(up, n) / (ew(up, n) + ew(dn, n))
    F["ibs"] = ((c - o.low) / rg).fillna(.5); F["ma20"] = (l - np.log(c.rolling(20).mean())) / (sd * np.sqrt(20)); F["ma50"] = (l - np.log(c.rolling(50).mean())) / (sd * np.sqrt(50)); F["hi252"] = l - l.rolling(252, min_periods=100).max(); F["hi20"] = l - l.rolling(20).max(); F["lo20"] = l - l.rolling(20).min(); s = np.sign(r); F["streak"] = s.groupby((s != s.shift()).cumsum()).cumcount().add(1) * s
    rv = lambda n: np.sqrt((r ** 2).rolling(n).mean() * 252) * 100
    F["rv5"], F["rv21"], F["rv63"] = np.log(rv(5)), np.log(rv(21)), np.log(rv(63)); F["vix"] = np.log(v); F["vix_1"], F["vix_5"] = F.vix.diff(), F.vix.diff(5); F["vix_10ma"] = F.vix - np.log(v.rolling(10).mean()); F["vix_63ma"] = F.vix - np.log(v.rolling(63).mean()); F["vix_pct"] = v.rolling(252, min_periods=100).rank(pct=True); F["vrp"] = F.vix - F.rv21
    F["skew"] = h.vol["skew"].reindex(c.index).ffill(limit=5).shift()      # published after the close: yesterday's value is the latest one known
    F["dow"] = c.index.weekday; k = c.groupby([c.index.year, c.index.month]); F["tdom"] = k.cumcount() + 1; F["tleft"] = k.cumcount(ascending=False) + still_to_come(c.index); F["month"] = c.index.month; return F
