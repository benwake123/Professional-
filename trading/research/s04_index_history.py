"""Index history back to 1950 for testing direction signals outside the options sample."""
import yfinance as yf, pandas as pd
out = []
for t, s in (("^GSPC", "SPX"), ("^NDX", "NDX"), ("^RUT", "RUT"), ("^VIX", "VIX")):
    d = yf.download(t, start="1950-01-01", auto_adjust=False, progress=False, multi_level_index=False).reset_index()
    d.columns = [c.lower().replace(" ", "_") for c in d.columns]
    out.append(d.assign(sym=s)); print(s, d.date.min().date(), d.date.max().date(), len(d))
pd.concat(out).to_parquet("data/index_long.parquet")
