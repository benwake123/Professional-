"""Shared set-up of the second research round: tapes (price, volatility, smile model, costs) for SPY, QQQ and IWM since 1990, and daily features."""
import json, duckdb, numpy as np, pandas as pd
from pathlib import Path
from optedge import config
from optedge.backtest.costs import spread_table
from optedge.backtest.fast import KNOTS, VIX_AT_HIGH, VIX_AT_LOW, Tape
from optedge.features.regime import FRESH_MAX, classify
EPOCH = np.datetime64("1970-01-01"); ERAS = (("91-00", "1991", "2000"), ("01-10", "2001", "2010"), ("11-16", "2011", "2016"), ("17-22", "2017", "2022")); INDEX = {"SPY": "SPX", "QQQ": "NDX", "IWM": "RUT"}


def smile_features(lv, ht, gap, fh, sk, tr, T): t = np.log(np.maximum(T, 1 / 365) * 365 / 14); z = lv - 3; return np.column_stack([np.ones(len(t)), lv, ht, t, ht * t, z * t, ht * ht, z * z, gap, gap * t, t * t, fh, fh * t, sk, sk * t, tr, tr * t])
def skew10(cb, idx): return ((cb["skew"].dropna().rolling(10, min_periods=1).mean().reindex(idx, method="ffill") - 120) / 10).clip(-2, 4).fillna(0.)
def trend(close): l = np.log(close); return ((l - np.log(close.rolling(200, min_periods=60).mean())) / (l.diff().rolling(63).std() * np.sqrt(200))).clip(-2.5, 2.5).fillna(0.)
def before(lv): return lv.shift().rolling(5, min_periods=3).mean()
def vol_gap(close, lv): r = np.log(close).diff(); return (.5 * np.log((r ** 2).ewm(span=10, min_periods=10).mean() * 252) + np.log(100) - lv.reindex(close.index)).clip(-2, 1.5)


def series(until):
    """Volatility indices and index prices up to `until`."""
    cb = pd.read_parquet("data/cboe.parquet")[:until]; X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= until]; ohlc = {k: X[X.sym == k].set_index("date")[["open", "low", "high", "close"]].sort_index() for k in ("SPX", "NDX", "RUT", "VIX")}
    vix = cb.vix.dropna(); f = Path("data/vxn_full.parquet")
    if not f.exists():
        import yfinance as yf
        d = {k: yf.Ticker(k).history(start="2001-01-01", auto_adjust=False).Close for k in ("^VXN", "^RVX")}; d = pd.DataFrame({k: v.set_axis(pd.DatetimeIndex(v.index).tz_localize(None).normalize()) for k, v in d.items()}); d.columns = ["vxn", "rvx"]; d.to_parquet(f)
    d = pd.read_parquet(f)[:until]; d = d.where((d > 5) & (d < 150)); lv = {"SPY": np.log(vix)}; rs = np.log(ohlc["SPX"].close).diff().rolling(63).std()
    for s, c in (("QQQ", "vxn"), ("IWM", "rvx")):
        px = ohlc[INDEX[s]].close; rr = np.log(np.log(px).diff().rolling(63).std() / rs.reindex(px.index)); q = pd.concat([np.log(d[c] / vix), rr], axis=1, keys=["y", "x"]).dropna()
        if len(q) > 500: b = np.polyfit(q.x[:"2022"], q.y[:"2022"], 1)
        else: b = (.5, .2)
        lv[s] = np.log(d[c].reindex(px.index).fillna(np.exp(b[1] + b[0] * rr) * vix.reindex(px.index)))
    return cb, vix, ohlc, lv


def true_opens(o, sym):
    """Index opening prints are stale (S&P 500 'opens' equal the last close until 2006), which would hide every overnight gap from a stop order.
    Use the ETF's own open, low and high relative to its close; before the ETF existed assume half of the day's move happened overnight."""
    e = pd.read_parquet("data/etf_ohlc.parquet"); e = e[e.sym == sym].set_index("date"); k = e[["open", "low", "high"]].div(e.close, axis=0).reindex(o.index); o = o.copy(); pc = o.close.shift(); has = k.open.notna(); half = pc * np.sqrt(o.close / pc)
    for c in ("low", "high"): o[c] = np.where(has, o.close * k[c], o[c])
    o["open"] = np.where(has, o.close * k.open, half.fillna(o.open)); o["low"] = o[["open", "low", "close"]].min(axis=1); o["high"] = o[["open", "high", "close"]].max(axis=1); return o[["open", "low", "high", "close"]]


def fit_smile(sym, lv, ht):
    """Smile coefficients from the real option surfaces of 2011-2022, never later data: at-the-money level here, slope and wings from s108."""
    d = json.load(open("data/smile_wings.json"))[sym if sym != "IWM" else "SPY"]; pin = np.zeros((3, 17)); pin[:, :len(KNOTS)] = d.get("pin", np.zeros((3, len(KNOTS)))); return np.vstack([np.array(d["coef"]), [d["m"], d["s"], 0., 0., d.get("q", .015)] + [0.] * 12, pin])


def tapes(until=config.VALID_END, start="1990-01-02", syms=("SPY", "QQQ")):
    cb, vix, ohlc, lv = series(until); ma = np.log(vix.rolling(63).mean()); rate = np.log1p(pd.read_parquet("data/treasury.parquet")["3_month"].astype(float) / 100); V = ohlc["VIX"]; out = {}
    for s in syms:
        o = ohlc[INDEX[s]].copy(); o = o[o.index >= start]; o = true_opens(o, s); D = o.index; v = np.log(vix.reindex(D)); off = pd.DataFrame({"open": np.log(V.open), "low": np.log(V.high), "high": np.log(V.low), "close": np.log(V.close)}).reindex(D); off = off.sub(off.close, axis=0).clip(-.6, .6).fillna(0.); off["high"] *= VIX_AT_HIGH; off["low"] *= VIX_AT_LOW
        base = lv[s].reindex(D); co = fit_smile(s, lv[s], None); out[s] = Tape(s, D, o.to_numpy(float), (off.add(base, axis=0)).to_numpy(), (off.add(v - ma.reindex(D), axis=0)).to_numpy(), vol_gap(ohlc[INDEX[s]].close, lv[s]).reindex(D).to_numpy(), before(lv[s]).reindex(D).to_numpy(), skew10(cb, D).to_numpy(), trend(ohlc[INDEX[s]].close).reindex(D).to_numpy(), rate.reindex(D, method="ffill").fillna(0).to_numpy(), co, spread_table(s))
    return out, cb, vix, ohlc


def features(sym, ohlc, cb):
    """Everything known at the close that a rule or a model may use."""
    o = ohlc[INDEX[sym]]; c, l = o.close, np.log(o.close); r = l.diff(); sd = r.rolling(63).std(); rg = (o.high - o.low).replace(0, np.nan); v = cb.vix.reindex(c.index).ffill(limit=3); R = classify(c, cb.vix, cb.vix3m, FRESH_MAX); F = pd.DataFrame({"state": R.state, "trend": R.trend / (sd * np.sqrt(200)), "stress_days": R.stress_days, "term": R.term}, index=c.index)
    for k in (1, 2, 3, 5, 10, 21, 63, 126, 252): F[f"z{k}"] = l.diff(k) / (sd * np.sqrt(k))
    up, dn = r.clip(lower=0), (-r).clip(lower=0); ew = lambda s, n: s.ewm(alpha=1 / n, min_periods=n).mean()
    for n in (2, 5, 14): F[f"rsi{n}"] = 100 * ew(up, n) / (ew(up, n) + ew(dn, n))
    F["ibs"] = ((c - o.low) / rg).fillna(.5); F["ma20"] = (l - np.log(c.rolling(20).mean())) / (sd * np.sqrt(20)); F["ma50"] = (l - np.log(c.rolling(50).mean())) / (sd * np.sqrt(50)); F["hi252"] = l - l.rolling(252, min_periods=100).max(); F["hi20"] = l - l.rolling(20).max(); F["lo20"] = l - l.rolling(20).min(); s = np.sign(r); F["streak"] = s.groupby((s != s.shift()).cumsum()).cumcount().add(1) * s
    rv = lambda n: np.sqrt((r ** 2).rolling(n).mean() * 252) * 100
    F["rv5"], F["rv21"], F["rv63"] = np.log(rv(5)), np.log(rv(21)), np.log(rv(63)); F["vix"] = np.log(v); F["vix_1"], F["vix_5"] = F.vix.diff(), F.vix.diff(5); F["vix_10ma"] = F.vix - np.log(v.rolling(10).mean()); F["vix_63ma"] = F.vix - np.log(v.rolling(63).mean()); F["vix_pct"] = v.rolling(252, min_periods=100).rank(pct=True); F["vrp"] = F.vix - F.rv21; F["skew"] = cb["skew"].reindex(c.index).ffill(limit=5).shift()  # published after the close: yesterday's value is the latest one known
    F["dow"] = c.index.weekday; k = c.groupby([c.index.year, c.index.month]); F["tdom"] = k.cumcount() + 1; F["tleft"] = k.cumcount(ascending=False); F["month"] = c.index.month; return F
