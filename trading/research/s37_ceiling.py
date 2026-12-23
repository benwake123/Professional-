"""How good can index timing honestly get? Each signal alone, then leave-one-year-out combinations, on the index itself (no option costs). <= 2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.features.timing import SIGNALS, timing_signals
from optedge.backtest.evaluate import nw_t
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; C = X.pivot(index="date", columns="sym", values="close")
C = C[(C.index >= "1989-01-01") & C.SPX.notna()]; cb = pd.read_parquet("data/cboe.parquet"); cb = cb[cb.index <= config.VALID_END]; t10 = pd.read_parquet("data/treasury.parquet")["10_year"]
B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END].pivot(index="date", columns="sym", values="adj")
cr = np.log(B.HYG / B.IEF).diff(10) if "HYG" in B and "IEF" in B else None
sec = [c for c in ("XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY") if c in B]; br = -(B[sec] > B[sec].rolling(50).mean()).mean(axis=1) if sec else None
A = np.sqrt(252 / 5); out = {}
for s in ("SPX", "NDX"):
    c = C[s].dropna(); S = timing_signals(c, cb.vix, cb.vix3m, t10, credit=cr, breadth=br); S = S[S.index >= "1990-06-01"]
    fw = (np.log(c.shift(-5) / c)).reindex(S.index); vol = np.log(c).diff().ewm(span=21).std().reindex(S.index) * np.sqrt(5); z = (fw / vol).clip(-4, 4); out[s] = (S, fw, z)
    print(f"\n{s}: buy & hold weekly-risk-adjusted Sharpe " + "  ".join(f"{a}-{b} {z[a:b].mean() / z[a:b].std() * A:.2f}" for a, b in (("1990", "2007"), ("2008", "2018"), ("2019", "2022"))))
    rows = []
    for k in SIGNALS:
        o = {"signal": k}
        for a, b in (("1990", "2007"), ("2008", "2018"), ("2019", "2022")):
            u, v = S[k][a:b], z[a:b]; m = u.notna() & v.notna()
            if m.sum() < 300 or u[m].std() == 0: o[f"{a}-{b}"] = "-"; continue
            q = u[m] >= u[m].quantile(.8) if k not in ("monthend", "newmonth", "fed") else u[m] > u[m][u[m] > 0].quantile(.3) if k != "fed" else u[m] > 0
            o[f"{a}-{b}"] = f"IC {np.corrcoef(u[m].rank(), v[m].rank())[0,1]:+.3f}  top {100 * fw[a:b][m][q].mean():+.2f}% vs {100 * fw[a:b][m][~q].mean():+.2f}%"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
