"""Shared single-stock research table: one row per liquid name-snapshot-bucket, with features and all structure returns."""
import numpy as np, pandas as pd
from optedge.data import stock_chains as sc
from optedge.features import stocks as sf
from optedge.backtest import stock_panel as sp

def stock_bars(until):
    B = pd.read_parquet("data/stk_bars.parquet"); B = B[B.date <= until]
    return {k: B.pivot(index="date", columns="sym", values=k).astype(float) for k in ("open","high","low","close","adj","volume")}

def meta_table(until, max_rs=.15, metaf="data/stk_meta.parquet"):
    m = pd.read_parquet(metaf); m = m[(m.date <= until) & (m.rs < max_rs) & (m.iv > .05) & (m.spot > 5)].copy()
    m["sym"] = m.sid.map(sc.symbols()).astype(object); m["date"] = m.date.astype("datetime64[ns]")
    return m

def sessions():
    return pd.DatetimeIndex(sorted(pd.read_parquet("data/bars.parquet").query("sym=='SPY'").date.unique())).astype("datetime64[ns]")

def next_earnings(m, until, sess):
    """Attach the first session that will react to the next scheduled report (sessions strictly after `date`)."""
    c = pd.read_parquet("data/earnings_calendar.parquet"); c = c[c.date <= pd.Timestamp(until) + pd.Timedelta(days=60)].dropna(subset=["date"])
    i = sess.searchsorted(c.date.astype("datetime64[ns]")); amc = (c.when == "After market close").to_numpy() & np.isin(c.date.astype("datetime64[ns]"), sess)
    sid = {s: k for k, s in sc.symbols().items()}
    e = pd.DataFrame({"sid": c.act_symbol.map(sid).to_numpy(float), "react": sess[np.minimum(i + amc, len(sess)-1)], "known_time": c.when.notna().to_numpy()})
    e = e.dropna(subset=["sid"]).astype({"sid": "int64"}).drop_duplicates(["sid","react"]).sort_values("react")
    m["sid"] = m.sid.astype("int64")
    m = pd.merge_asof(m.sort_values("date"), e, left_on="date", right_on="react", by="sid", direction="forward", allow_exact_matches=False)
    m["de"] = (m.react - m.date).dt.days
    return m

def trades(until, tf="data/stk_trades.parquet"):
    t = pd.read_parquet(tf); t["date"] = t.date.astype("datetime64[ns]"); t["sid"] = t.sid.astype("int64")
    return t[t.date <= until]
