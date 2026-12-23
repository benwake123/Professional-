"""Low-dimensional market-timing signals with an economic reason behind each one. Every value at date t uses closes up to t only.

All signals are oriented so that a HIGHER value should mean a HIGHER 5-session index return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

SIGNALS = ("term", "spike", "oversold", "trend", "vrp", "monthend", "newmonth", "fed", "credit", "breadth")


def sessions_left(idx: pd.DatetimeIndex) -> pd.Series:
    """Trading sessions remaining in the month. Uses the exchange calendar, which is known in advance."""
    from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday

    class NYSE(AbstractHolidayCalendar):
        rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
                 Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday), Holiday("July4", month=7, day=4, observance=nearest_workday),
                 USLaborDay, USThanksgivingDay, Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
    end = idx[-1] + pd.offsets.MonthEnd(1)
    bd = pd.bdate_range(idx[0], end).difference(NYSE().holidays(idx[0], end))
    cnt = pd.Series(1, bd.union(idx))
    left = cnt.groupby(cnt.index.to_period("M")).transform(lambda s: s[::-1].cumsum()[::-1]) - 1
    return left.reindex(idx)


def timing_signals(close: pd.Series, vix: pd.Series, vix3m: pd.Series, y10: pd.Series, var_fc: pd.Series | None = None,
                   credit: pd.Series | None = None, breadth: pd.Series | None = None) -> pd.DataFrame:
    idx = close.index; r = close.pct_change().fillna(0); lr = np.log(close).diff()
    vix, vix3m = vix.reindex(idx).ffill(limit=3), vix3m.reindex(idx).ffill(limit=3)
    y = y10.reindex(idx).ffill() / 100; dur = (1 - (1 + y / 2) ** -20) / y
    bond = (-dur * y.diff() + y.shift() / 252).fillna(0)
    m = idx.to_period("M"); rel = (1 + r).groupby(m).cumprod() - (1 + bond).groupby(m).cumprod()
    left = sessions_left(idx); sd = lr.rolling(21).std()
    rv = var_fc.reindex(idx) if var_fc is not None else (lr ** 2).ewm(span=21).mean() * 252
    f = pd.read_csv(config.ROOT / "optedge/data/fomc.csv", parse_dates=["date"]).date.sort_values()
    nxt = pd.Series(np.busday_count(idx.values.astype("datetime64[D]"), f.to_numpy()[np.minimum(f.searchsorted(idx), len(f) - 1)].astype("datetime64[D]")), idx)
    return pd.DataFrame({
        "term": np.log(vix / vix3m),
        "spike": np.log(vix / vix.rolling(10).mean()),
        "oversold": -(np.log(close).diff(5) / (sd * np.sqrt(5))),
        "trend": np.log(close / close.rolling(200).mean()) / (sd * np.sqrt(200)),
        "vrp": np.log(vix / 100) - .5 * np.log(rv),
        "monthend": np.where(left.between(3, 6), -rel / (sd * np.sqrt(15)), 0.),
        "newmonth": np.where(left.between(0, 1), np.clip(rel / (sd * np.sqrt(21)), 0, None), 0.),
        "fed": np.where(nxt.between(1, 5), 1., 0.),
        "credit": credit.reindex(idx) if credit is not None else np.nan,
        "breadth": breadth.reindex(idx) if breadth is not None else np.nan,
    }, index=idx)
