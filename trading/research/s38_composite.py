"""Combine the timing signals. Returns measured in units of IMPLIED vol (what an option buyer pays for). Leave-one-year-out; nothing after 2022."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
from optedge import config
from optedge.features.timing import timing_signals
X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= config.VALID_END]; C = X.pivot(index="date", columns="sym", values="close"); C = C[(C.index >= "1989-01-01") & C.SPX.notna()]
cb = pd.read_parquet("data/cboe.parquet"); cb = cb[cb.index <= config.VALID_END]; t10 = pd.read_parquet("data/treasury.parquet")["10_year"]
B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END].pivot(index="date", columns="sym", values="adj"); sec = [c for c in ("XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY") if c in B]
br = -(B[sec] > B[sec].rolling(50).mean()).mean(axis=1); A = np.sqrt(252 / 5)
sh = lambda p: np.nanmean(p) / np.nanstd(p) * A
def panel(s):
    c = C[s].dropna(); S = timing_signals(c, cb.vix, cb.vix3m, t10, breadth=br); S = S[S.index >= "1990-06-01"]
    # NDX implied vol proxied by VIX scaled with the trailing realised-vol ratio
    lr = np.log(C[s]).diff(); lx = np.log(C.SPX).diff(); ratio = (lr.rolling(63).std() / lx.rolling(63).std()).clip(.8, 2.2) if s == "NDX" else 1.
    iv = (cb.vix.reindex(S.index).ffill() / 100 * (ratio if np.isscalar(ratio) else ratio.reindex(S.index))) * np.sqrt(5 / 252)
    fw = c.shift(-5).reindex(S.index) / c.reindex(S.index) - 1
    return S, (fw / iv).clip(-5, 5), fw
def loyo(S, z, cols, first="1990", mode="ridge", lam=300.):
    m = z.notna() & S[cols].notna().all(axis=1) & (S.index >= first); D, y = S.loc[m, cols], z[m]; pred = pd.Series(np.nan, D.index)
    for Y in D.index.year.unique():
        te = D.index.year == Y; a, b = D.index[te][0], D.index[te][-1]; tr = ~te & ~((D.index > a - pd.Timedelta(days=14)) & (D.index < b + pd.Timedelta(days=14)))
        mu, sd = D[tr].mean(), D[tr].std(); U, V = ((D[tr] - mu) / sd).clip(-3, 3).to_numpy(), ((D[te] - mu) / sd).clip(-3, 3).to_numpy(); ym = y[tr].mean()
        if mode == "equal": pred[te] = V.mean(axis=1)
        else:
            w, _ = nnls(np.vstack([U, np.sqrt(lam) * np.eye(len(cols))]), np.r_[y[tr] - ym, np.zeros(len(cols))]); pred[te] = ym + V @ w
    return pred, y
sets = {"4 core": ["term","spike","oversold","vrp"], "core+calendar": ["term","spike","oversold","vrp","monthend","newmonth"], "all 9": ["term","spike","oversold","trend","vrp","monthend","newmonth","fed","breadth"],
        "no term (since 1990)": ["spike","oversold","vrp","monthend","newmonth"], "no term + trend": ["spike","oversold","trend","vrp","monthend","newmonth"]}
for s in ("SPX", "NDX"):
    S, z, fw = panel(s); rows = []
    for nm, cols in sets.items():
        for mode in ("equal", "ridge"):
            first = "2009-10" if "term" in cols else "1990-06"; p, y = loyo(S, z, cols, first, mode); q = p if mode == "ridge" else .08 + .08 * (p - p.mean()) / p.std()
            w = (q / .10).clip(0, 3); o = {"signals": nm, "fit": mode, "IC": np.corrcoef(p.rank(), y.rank())[0, 1], "avg pos": w.mean()}
            for a, b in (("1990", "2007"), ("2008", "2018"), ("2019", "2022")): o[f"hold {a[2:]}-{b[2:]}"] = sh(y[a:b]) if len(y[a:b]) > 200 else np.nan; o[f"timed {a[2:]}-{b[2:]}"] = sh((w * y)[a:b]) if len(y[a:b]) > 200 else np.nan
            o["hold all"], o["timed all"] = sh(y), sh(w * y); rows.append(o)
    print(f"\n{s} (Sharpe of implied-vol-scaled weekly positions, before option costs)"); print(pd.DataFrame(rows).round(2).to_string(index=False))
