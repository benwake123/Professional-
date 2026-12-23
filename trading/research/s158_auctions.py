"""Treasury auctions of 10- and 30-year debt: prices are said to sag in the days before an auction (dealers make room) and to recover afterwards. Yields since 1980, TLT since 2002. Nothing after 2022."""
import io, json, requests, numpy as np, pandas as pd
from pathlib import Path
pd.set_option("display.width", 220); F = Path("data/r3_auctions.parquet")
def auctions():
    if not F.exists():
        rows = []; url = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
        for t in ("Bond", "Note"):
            r = requests.get(url, params={"fields": "auction_date,security_type,security_term,offering_amt,reopening,inflation_index_security", "filter": f"security_type:eq:{t}", "page[size]": 10000, "sort": "auction_date"}, timeout=60); rows += r.json()["data"]
        pd.DataFrame(rows).assign(auction_date=lambda d: pd.to_datetime(d.auction_date)).to_parquet(F)
    return pd.read_parquet(F)
if __name__ == "__main__":
    A = auctions(); print(A.groupby(["security_type", "security_term"]).auction_date.agg(["count", "min", "max"]).sort_values("count", ascending=False).head(14).to_string()); A = A[(A.inflation_index_security != "Yes") & (A.auction_date <= "2022-12-31")]
    term = A.security_term.str.extract(r"(\d+)-Year(?:\s+(\d+)-Month)?").astype(float).fillna(0); A["yrs"] = term[0] + term[1] / 12; long30, ten = A[A.yrs >= 28].auction_date.drop_duplicates(), A[(A.yrs > 9) & (A.yrs <= 10.1)].auction_date.drop_duplicates(); seven = A[(A.yrs > 6) & (A.yrs <= 7.1)].auction_date.drop_duplicates(); twenty = A[(A.yrs > 19) & (A.yrs <= 20.1) & (A.auction_date > "2015")].auction_date.drop_duplicates()
    X = pd.read_parquet("data/r3_assets.parquet"); t = X[(X.sym == "TLT") & (X.date <= "2022-12-31")].set_index("date").adj_close.astype(float); r = 1e4 * np.log(t).diff().dropna()
    Y = pd.read_parquet("data/r3_yields.parquet"); print(Y.columns.tolist(), Y.index.min()); y30 = Y[[c for c in Y.columns if "30" in str(c)][0]].dropna()[:"2022-12-31"] if any("30" in str(c) for c in Y.columns) else None
    dur = lambda y: (1 - (1 + y / 200) ** -60) / (y / 100); q = -1e4 * (y30.diff() / 100) * dur(y30.shift()) if y30 is not None else None; q = q.dropna()
    for nm, ev in (("30-year", long30), ("10-year", ten), ("20-year (since 2020)", twenty), ("7-year", seven)):
        for what, s, a, b in (("TLT 2002-2022", r, "2002-08", "2022"), ("TLT 2002-10", r, "2002-08", "2010"), ("TLT 2011-22", r, "2011", "2022"), ("30y from yields 1980-2002", q, "1980", "2002-07")):
            s = s[a:b]; e = [d for d in ev if s.index[8] <= d <= s.index[-12]]
            if len(e) < 12: continue
            i = s.index.searchsorted(pd.DatetimeIndex(e)); M = np.array([[s.iloc[k + j] for j in range(-6, 9)] for k in i]); mu = s.mean(); M = M - 0; c = lambda lo, hi: M[:, lo + 6:hi + 7].sum(1); f = lambda v: f"{v.mean():+.0f} (t {v.mean() / v.std() * np.sqrt(len(v)):+.1f})"; print(f"{nm:22s}{what:28s} n={len(e):4d} usual day {mu:+.1f} | 5 before {f(c(-5, -1))} | auction day {f(c(0, 0))} | next 1 {f(c(1, 1))} | next 3 {f(c(1, 3))} | next 5 {f(c(1, 5))} | day by day " + " ".join(f"{v:+.0f}" for v in M.mean(0)))
