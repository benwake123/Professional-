"""Daily bars, volatility indices and rates."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from .. import config

TICKERS = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "SMH", "XBI",
           "TLT", "IEF", "SHY", "HYG", "LQD", "GLD", "USO", "UUP", "EEM", "EFA", "RSP", "MDY"]
CBOE = ("VIX", "VIX9D", "VIX3M", "VVIX", "SKEW")
UA = {"User-Agent": "Mozilla/5.0"}


def download_bars(tickers=TICKERS, start="2004-01-01") -> pd.DataFrame:
    """Long table [date, sym, open, high, low, close, adj, volume]; close is split- but not dividend-adjusted."""
    import yfinance as yf

    df = yf.download(list(tickers), start=start, auto_adjust=False, progress=False, threads=True, group_by="ticker")
    out = []
    for t in tickers:
        d = df[t].dropna(subset=["Close"]).reset_index()
        d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
        out.append(d.assign(sym=t).rename(columns={"adj_close": "adj"})[["date", "sym", "open", "high", "low", "close", "adj", "volume"]])
    return pd.concat(out, ignore_index=True)


def download_cboe() -> pd.DataFrame:
    cols = {}
    for n in CBOE:
        r = requests.get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{n}_History.csv", headers=UA, timeout=20)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        d["DATE"] = pd.to_datetime(d["DATE"])
        cols[n.lower()] = d.set_index("DATE")["CLOSE" if "CLOSE" in d else n].astype(float)
    return pd.DataFrame(cols).sort_index().rename_axis("date")


def refresh() -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    download_bars().to_parquet(config.DATA / "bars.parquet")
    download_cboe().to_parquet(config.DATA / "cboe.parquet")


def bars(field="close", unlock=None) -> pd.DataFrame:
    d = pd.read_parquet(config.DATA / "bars.parquet")
    d = d[d.date <= config.research_cutoff(unlock)]
    return d.pivot(index="date", columns="sym", values=field)


def cboe(unlock=None) -> pd.DataFrame:
    d = pd.read_parquet(config.DATA / "cboe.parquet")
    return d[d.index <= config.research_cutoff(unlock)]


def rates(index: pd.DatetimeIndex) -> pd.Series:
    """3-month Treasury yield as a continuous rate, lagged one day (published after the close)."""
    d = pd.read_parquet(config.DATA / "treasury.parquet")
    s = np.log1p(d["3_month"].astype(float) / 100)
    return s.reindex(s.index.union(index)).ffill().shift(1).reindex(index).bfill()
