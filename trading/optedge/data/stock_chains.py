"""Single-stock option snapshots (DoltHub post-no-preference/options), 2019 onward.

Snapshots are taken a few times a week, cover ~3 expiries per name, and include weekend and
holiday runs that merely repeat the previous session. Those are mapped to the session they
describe and de-duplicated, otherwise stale prices would look like tradable ones.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .. import config

COLS = {"date": "DATE", "act_symbol": "VARCHAR", "expiration": "DATE", "strike": "DOUBLE", "call_put": "VARCHAR", "bid": "DOUBLE",
        "ask": "DOUBLE", "vol": "DOUBLE", "delta": "DOUBLE", "gamma": "DOUBLE", "theta": "DOUBLE", "vega": "DOUBLE", "rho": "DOUBLE"}


def ingest(csv: str, sessions: pd.DatetimeIndex, max_dte: int = 100) -> None:
    """CSV -> data/stk_chain.parquet with a session date `d` (days since epoch) and integer symbol ids."""
    con = duckdb.connect()
    con.execute("set memory_limit='14GB'; set threads=14; set preserve_insertion_order=false")
    snaps = con.execute(f"select distinct date from read_csv('{csv}', header=true, columns={COLS})").df()["date"]
    s = pd.DataFrame({"date": pd.to_datetime(snaps)}).sort_values("date")
    s["session"] = sessions[sessions.searchsorted(s.date, side="right") - 1]
    s = s.drop_duplicates("session", keep="first")            # earliest snapshot of each session wins
    con.register("snap", s)
    con.execute(f"""create temp table raw as select r.*, snap.session from read_csv('{csv}', header=true, columns={COLS}) r
                    join snap on snap.date = r.date
                    where r.ask > 0 and r.bid >= 0 and r.ask >= r.bid and r.expiration > snap.session and r.expiration - snap.session::date <= {max_dte}""")
    con.execute("create temp table syms as select act_symbol, (row_number() over (order by act_symbol) - 1)::int as sid from (select distinct act_symbol from raw)")
    con.execute(f"copy syms to '{config.DATA}/stk_syms.parquet' (format parquet)")
    con.execute(f"""copy (select date_diff('day', date '1970-01-01', session::date)::int d, sid, date_diff('day', date '1970-01-01', expiration)::int e,
                    strike::double k, (case when call_put='Call' then 1 else -1 end)::tinyint cp, bid::float bid, ask::float ask,
                    vol::float iv, delta::float delta, vega::float vega
                    from raw join syms using (act_symbol) order by d, sid, e, k, cp) to '{config.DATA}/stk_chain.parquet' (format parquet, compression zstd, row_group_size 500000)""")


def symbols() -> pd.Series:
    return pd.read_parquet(config.DATA / "stk_syms.parquet").set_index("sid").act_symbol


def load(unlock: str | None = None, until: str | None = None) -> dict:
    """Columns as numpy arrays sorted by (d, sid, e, k, cp)."""
    cut = pd.Timestamp(until or config.research_cutoff(unlock))
    c = (cut - pd.Timestamp("1970-01-01")).days
    return duckdb.connect().execute(f"select * from '{config.DATA}/stk_chain.parquet' where d <= {c} order by d, sid, e, k, cp").fetchnumpy()
