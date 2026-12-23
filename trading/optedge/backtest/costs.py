"""Today's trading costs applied to historical mid prices.

Spreads on SPY/QQQ options narrowed three- to fourfold since 2008-2018, so the quoted spread of
2010 says little about what a trade costs now. This measures the typical (median) full spread in
basis points of the ETF price during 2021-2022 by delta and days to expiry, then rebuilds bid and
ask around each historical mid. Trades still buy the ask and sell the bid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

DELTA_EDGES = np.array([0., .03, .07, .12, .18, .25, .33, .42, .55, .70, 1.01])
DTE_EDGES = np.array([-1, 1, 4, 11, 20, 46, 400])


def spread_table(sym: str, y0: int = 2021, y1: int = 2022) -> np.ndarray:
    """Median full spread / ETF price, shape (delta bin, dte bin)."""
    import duckdb                                                  # only the research needs it
    px = pd.read_parquet(config.DATA / "bars.parquet"); px = px[px.sym == sym][["date", "close"]]
    con = duckdb.connect(); con.register("px", px)
    d = con.execute(f"""select abs(delta) ad, c.e - c.d dte, (ask - bid) / px.close sp from read_parquet('{config.DATA}/chain_{sym}.parquet') c
        join px on px.date = date '1970-01-01' + c.d::int where bid > 0 and year(px.date) between {y0} and {y1} and c.e - c.d <= 90""").df()
    i, j = np.digitize(d.ad, DELTA_EDGES) - 1, np.digitize(d.dte, DTE_EDGES, right=True) - 1
    t = d.sp.groupby([i, j]).median().unstack().reindex(index=range(len(DELTA_EDGES) - 1), columns=range(len(DTE_EDGES) - 1))
    return t.ffill(axis=1).bfill(axis=1).ffill().bfill().to_numpy()


def modernize(ch, spot: pd.Series, table: np.ndarray, floor: float = 0.0) -> None:
    """Replace bid/ask in place with mid -/+ half of today's typical spread (never narrower than one cent at a $450 ETF price)."""
    c = ch.c; mid = .5 * (c["bid"].astype(float) + c["ask"].astype(float)); live = c["bid"] > 0
    s = np.repeat(spot.reindex(ch.dates).to_numpy(float), np.diff(ch.start)); dte = c["e"].astype(int) - np.repeat(ch.days.astype(int), np.diff(ch.start))
    i = np.clip(np.digitize(np.abs(c["delta"].astype(float)), DELTA_EDGES) - 1, 0, len(DELTA_EDGES) - 2); j = np.clip(np.digitize(dte, DTE_EDGES, right=True) - 1, 0, len(DTE_EDGES) - 2)
    hs = .5 * np.maximum(table[i, j], max(floor, .01 / 450)) * s; hs = np.minimum(hs, .5 * mid)
    c["bid"] = np.where(live, np.maximum(mid - hs, 1e-4), c["bid"]).astype(np.float32); c["ask"] = np.where(live, mid + hs, c["ask"]).astype(np.float32)
