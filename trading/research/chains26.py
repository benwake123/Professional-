"""Full option chains of 2026 for SPY, QQQ, GLD and TLT, saved every evening by github.com/oceanyang2024 (MIT licence) from Yahoo. LOCKED: only January and February 2026 may be read, for calibrating
prices and spreads, until the strategy is frozen. Opening the rest needs a reason, which is logged."""
import sys, json, time, glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
SRC = Path("data/chains2026"); FREE = "2026-02-27"


def _day(a):
    sym, d, max_dte = a; out = []
    for f in sorted(glob.glob(f"{d}/*.csv")):
        e = pd.Timestamp(Path(f).stem); t = pd.Timestamp("-".join(Path(d).parts[-3:]))
        if not 0 <= (e - t).days <= max_dte: continue
        try: x = pd.read_csv(f, usecols=["strike", "bid", "ask", "volume", "openInterest", "type", "lastTradeDate"])
        except (ValueError, pd.errors.EmptyDataError): continue
        out.append(pd.DataFrame({"date": t, "e": e, "k": x.strike, "cp": np.where(x.type == "call", 1, -1), "bid": x.bid.fillna(0.), "ask": x.ask.fillna(0.), "oi": x.openInterest.fillna(0), "last": pd.to_datetime(x.lastTradeDate, utc=True).max()}))
    return pd.concat(out) if out else None


def load(sym, start="2026-01-01", end=FREE, max_dte=70, unlock=None):
    """One row per option and evening. Evenings without a session (holidays, weekends) and repeated snapshots are dropped."""
    if pd.Timestamp(end) > pd.Timestamp(FREE):
        if not unlock: raise PermissionError("2026 after February is locked until the strategy is frozen")
        with open("reports/holdout_access.jsonl", "a") as f: f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "what": f"chains2026 {sym} to {end}", "reason": unlock}) + "\n")
    p = SRC / f"{sym}_{start}_{end}_{max_dte}.parquet"
    if p.exists(): return pd.read_parquet(p)
    days = [d for d in sorted(glob.glob(f"{SRC}/{sym.lower()}-option/data/*/*/*")) if start <= "-".join(Path(d).parts[-3:]) <= end]
    with ProcessPoolExecutor(6) as ex: Q = pd.concat([x for x in ex.map(_day, [(sym, d, max_dte) for d in days]) if x is not None])
    px = closes([sym])[sym]; Q = Q[Q.date.isin(px.index)]; Q["spot"] = px.reindex(Q.date).to_numpy(); Q["dte"] = (Q.e - Q.date).dt.days; Q.to_parquet(p); return pd.read_parquet(p)      # not Q itself: an evening with an empty file makes its prices plain objects in memory, which nothing can sort


def closes(syms, start="2025-11-01"):
    p = SRC / "closes.parquet"
    if not p.exists():
        import yfinance as yf
        d = yf.download(["SPY", "QQQ", "GLD", "TLT", "IWM"], start=start, auto_adjust=False, progress=False); d["Close"].to_parquet(p)
    d = pd.read_parquet(p); d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize(); return d[syms]
