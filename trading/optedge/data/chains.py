"""Compact option-chain store with fast contract lookup.

A chain is held as flat numpy columns sorted by (day, contract key), so the same contract can
be re-quoted on a later day with a binary search. Quotes are never filtered using information
from after the entry date (Duarte et al., "Too Good to Be True", show how that fakes profits).
"""
from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from .. import config

EPOCH = np.datetime64("1970-01-01")


def build(sym: str, max_dte: int = 100) -> int:
    """Raw archive -> compact parquet. Drops only quotes that are unusable at the time they are seen."""
    src, dst = config.RAW / f"{sym}_options.parquet", config.DATA / f"chain_{sym}.parquet"
    con = duckdb.connect()
    con.sql(f"""copy (
        select date_diff('day', date '1970-01-01', date::date)::int as d,
               date_diff('day', date '1970-01-01', expiration::date)::int as e,
               strike::double as k, (case when lower(type)='call' then 1 else -1 end)::tinyint as cp,
               bid::float as bid, ask::float as ask, implied_volatility as iv, delta, gamma, vega, theta,
               coalesce(volume,0)::int as vol, coalesce(open_interest,0)::int as oi
        from '{src}'
        where expiration::date >= date::date and expiration::date - date::date <= {max_dte}
          and ask > 0 and bid >= 0 and ask >= bid
        order by d, e, k, cp) to '{dst}' (format parquet, compression zstd)""")
    return con.execute(f"select count(*) from '{dst}'").fetchone()[0]


def key(e, k, cp):
    """Unique int64 per contract: expiry day, strike in tenths of a cent, side."""
    return (np.asarray(e, np.int64) * 100_000_000 + np.rint(np.asarray(k) * 1000).astype(np.int64)) * 2 + (np.asarray(cp) > 0)


@dataclass
class Chain:
    sym: str
    days: np.ndarray      # unique day numbers
    start: np.ndarray     # row offsets per day, len = days + 1
    c: dict               # columns
    key: np.ndarray

    def day_slice(self, i: int) -> slice:
        return slice(self.start[i], self.start[i + 1])

    def find(self, day, e, k, cp) -> np.ndarray:
        """Row of each contract on the given day index, -1 when not quoted."""
        day = np.asarray(day); q = key(e, k, cp); out = np.full(day.size, -1, np.int64)
        for i in range(day.size):
            a, b = self.start[day[i]], self.start[day[i] + 1]; j = a + np.searchsorted(self.key[a:b], q[i])
            if j < b and self.key[j] == q[i]:
                out[i] = j
        return out

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(EPOCH + self.days.astype("timedelta64[D]"))


def load(sym: str, unlock: str | None = None, since: str | None = None) -> Chain:
    cut = (np.datetime64(config.research_cutoff(unlock)) - EPOCH).astype(int)
    lo = (np.datetime64(since) - EPOCH).astype(int) if since else 0
    t = duckdb.connect().execute(f"select * from '{config.DATA}/chain_{sym}.parquet' where d <= {cut} and d >= {lo}").fetchnumpy()
    c = {n: np.asarray(v) for n, v in t.items()}
    k = key(c["e"], c["k"], c["cp"])
    o = np.lexsort((k, c["d"]))
    c = {n: v[o] for n, v in c.items()}
    days, start = np.unique(c["d"], return_index=True)
    return Chain(sym, days, np.append(start, c["d"].size), c, k[o])
