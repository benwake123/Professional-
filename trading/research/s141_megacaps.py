"""Calls on the biggest single stocks, real quotes 2019-2022 (DoltHub). Universe: the N names with the highest dollar volume over the 63 sessions BEFORE each day. Net of the full spread. By weekday of entry, next to QQQ calls on the same days."""
import sys, time, numpy as np, pandas as pd, duckdb
sys.path.insert(0, "research")
from optedge.data import stock_chains as sc; from optedge.backtest import stock_panel as sp
pd.set_option("display.width", 230); t0 = time.time(); UNTIL = "2022-12-31"
B = pd.read_parquet("data/stk_bars.parquet", columns=["date", "sym", "close", "volume"]); B = B[B.date <= UNTIL]; dv = (B.assign(v=B.close.astype(float) * B.volume).pivot(index="date", columns="sym", values="v").rolling(63, min_periods=40).mean().shift()); rk = dv.rank(axis=1, ascending=False); rk = rk.stack().rename("rank").reset_index(); inv = {v: k for k, v in sc.symbols().items()}; rk["sid"] = rk.sym.map(inv); rk = rk.dropna(subset=["sid"]).query("rank<=50").astype({"sid": "int32"}); rk["date"] = rk.date.astype("datetime64[us]")
con = duckdb.connect(); con.register("rk", rk[["date", "sid", "rank", "sym"]]); t = con.execute(f"select t.*, rk.rank, rk.sym from 'data/stk_trades.parquet' t join rk using (date, sid) where st in ('call50','call30','call20','cs3015','straddle') and t.date <= '{UNTIL}'").df(); print(len(t), t.st.unique(), f"{time.time() - t0:.0f}s"); print("names ever in the top 10:", sorted(rk[rk["rank"] <= 10].sym.unique()))
t["dow"] = t.date.dt.dayofweek; t["yr"] = t.date.dt.year; H = {0: 4, 2: 5, 4: 5}; rows = []
for st in t.st.unique():
    for b in (0, 1, 2):
        for N in (10, 20, 50):
            for d, h in H.items():
                q = t[(t.st == st) & (t.b == b) & (t["rank"] <= N) & (t.dow == d)]; r = sp.net_return(q, h); g = (q.cash + q.hs0 + q[f"g{h}"]) / q.ml if False else None; ok = r.notna(); 
                if ok.sum() < 200: continue
                day = r[ok].groupby(q.date[ok]).mean(); rows.append((st, b, N, "Mon Wed Fri".split()[d // 2], h, ok.sum(), 100 * r[ok].mean(), 100 * (r[ok] > 0).mean(), 100 * day.mean(), day.mean() / day.std() * np.sqrt(len(day)), *[100 * day[day.index.year == y].mean() for y in (2019, 2020, 2021, 2022)], 100 * (q.hs0[ok] * 2 / q.ml[ok]).median()))
A = pd.DataFrame(rows, columns=["structure", "expiry", "top N", "entered", "days held", "n", "avg%", "win%", "avg per day%", "t", "2019", "2020", "2021", "2022", "spread% of price"]); print(A.round(1).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
