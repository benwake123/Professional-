"""Daily bars for every optionable name (Yahoo). Names with no data are recorded: they are mostly delisted."""
import sys, time, pandas as pd, yfinance as yf
syms = [s.strip() for s in open(sys.argv[1])]; t0 = time.time(); out, miss = [], []
for i in range(0, len(syms), 200):
    b = syms[i:i+200]; ym = {s: s.replace(".", "-") for s in b}
    d = yf.download(list(ym.values()), start="2017-06-01", auto_adjust=False, progress=False, threads=True, group_by="ticker")
    for s, y in ym.items():
        try: x = d[y].dropna(subset=["Close"])
        except KeyError: x = pd.DataFrame()
        if len(x) < 30: miss.append(s); continue
        x = x.reset_index(); x.columns = [str(c).lower().replace(" ", "_") for c in x.columns]
        out.append(x.rename(columns={"adj_close": "adj"}).assign(sym=s)[["date","sym","open","high","low","close","adj","volume"]])
    print(i + len(b), len(out), "ok", len(miss), "missing", f"{time.time()-t0:.0f}s", flush=True)
B = pd.concat(out); B["volume"] = B.volume.astype(float)
for c in ("open","high","low","close","adj"): B[c] = B[c].astype("float32")
B.to_parquet("data/stk_bars.parquet"); pd.Series(miss, name="sym").to_frame().to_parquet("data/stk_missing.parquet"); print("done", len(B), "rows; missing:", len(miss), miss[:40])
