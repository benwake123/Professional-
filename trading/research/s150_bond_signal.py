"""Bonds up over the last days -> larger calls. Checked on 1998-2010, which had no part in choosing it (10-year yield instead of TLT, model option prices), and with other look-backs."""
import time; from bench import *
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); D = b.D; early = lambda z, w: (z >= .5) & (w < 2); y = pd.read_parquet("data/r3_yields.parquet"); y10 = y.DGS10.reindex(D).ffill(limit=5); pct = lambda x, n=252: x.rolling(n, min_periods=100).rank(pct=True); f3 = lambda q: np.nan_to_num(np.select([q > 2 / 3, q > 1 / 3], [1.5, 1.], .5) * np.where(q.isna(), np.nan, 1), nan=1.)
    rows = [b.row("weekday rule only", lambda real: b.standard(real, call_on=early))]
    for n in (1, 3, 5, 10, 21, 63, 126, 252): q = pct(-y10.diff(n).shift(0)); rows.append(b.row(f"10-year yield down over {n} days", lambda real: b.standard(real, call_on=early, call_units=f3(q))))
    q5 = pct(-y10.diff(5).shift(1)); rows.append(b.row("same, 5 days, one day late", lambda real: b.standard(real, call_on=early, call_units=f3(q5))))
    q5 = pct(-y10.diff(5)); rows.append(b.row("5 days, spreads too", lambda real: b.standard(real, call_on=early, call_units=f3(q5), spread_units=f3(q5)))); rows.append(b.row("5 days, OPPOSITE sign", lambda real: b.standard(real, call_on=early, call_units=f3(1 - q5)))); rows.append(b.row("5 days, calls every weekday", lambda real: b.standard(real, call_units=f3(q5)))); rows.append(b.row("   calls every weekday, without", lambda real: b.standard(real)))
    show(rows); print(f"{time.time() - t0:.0f}s")
