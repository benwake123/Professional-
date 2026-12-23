"""Assemble the single-stock ML table (research window only): features at entry, gross returns and costs at exit."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from stk_common import *
from optedge import config
from optedge.data import market
from optedge.features.build import market_features
unlock = sys.argv[1] if len(sys.argv) > 1 else "stocks"; tag = sys.argv[2] if len(sys.argv) > 2 else ""
until = config.research_cutoff(unlock); t0 = time.time()
sess = sessions(); sess = sess[sess <= until]
allm = pd.read_parquet(f"data/stk_meta{tag}.parquet"); allm["date"] = allm.date.astype("datetime64[ns]"); allm["sid"] = allm.sid.astype("int64")
allm = allm[(allm.date <= until) & allm.iv.between(.05, 4)]
# --- chain features, all names, per snapshot
W = {k: allm.pivot_table(index=["sid","date"], columns="b", values=k) for k in ("iv","rs","pcp","skew")}
C = pd.DataFrame({"iv0": W["iv"][0], "iv1": W["iv"][1], "iv2": W["iv"][2], "pcp": W["pcp"].mean(axis=1), "sk0": W["skew"][0], "sk1": W["skew"][1], "sk2": W["skew"][2], "rsm": W["rs"].median(axis=1)})
C["spot"] = allm.groupby(["sid","date"]).spot.median()
ivx = C.iv1.fillna(C.iv2).fillna(C.iv0); C["ivx"] = ivx
C["ts01"], C["ts12"] = np.log(C.iv0/C.iv1), np.log(C.iv1/C.iv2)
g = C.groupby(level=0)
for k in (1, 3, 6):
    C[f"div{k}"] = np.log(C.ivx) - np.log(g.ivx.shift(k)); C[f"dpcp{k}"] = C.pcp - g.pcp.shift(k); C[f"ret_s{k}"] = np.log(C.spot/g.spot.shift(k))
C["dsk3"] = C.sk1 - g.sk1.shift(3)
C["iv_rank"] = g.ivx.transform(lambda x: x.rolling(120, min_periods=30).rank(pct=True)); C["iv_z"] = g.ivx.transform(lambda x: (np.log(x) - np.log(x).rolling(120, min_periods=30).mean())/np.log(x).rolling(120, min_periods=30).std())
C["pcp_m"] = g.pcp.transform(lambda x: x.rolling(12, min_periods=4).mean()); C["lspot"] = np.log(C.spot)
# --- bars
B = stock_bars(until); idx = B["close"].index.astype("datetime64[ns]")
for k in B: B[k].index = idx
mk = np.log(market.bars("adj", unlock).SPY).diff(); mk.index = mk.index.astype("datetime64[ns]")
F = sf.bar_features(B, mk); print("bar features", f"{time.time()-t0:.0f}s", flush=True)
sid = {s: k for k, s in sc.symbols().items()}
cal = pd.read_parquet("data/earnings_calendar.parquet"); cal["date"] = cal.date.astype("datetime64[ns]"); cal = cal[cal.date <= pd.Timestamp(until) + pd.Timedelta(days=60)]
E = sf.earnings_features(idx, cal, B["adj"])
rows = C.reset_index()[["sid","date"]]; rows["sym"] = rows.sid.map(sc.symbols())
ci = B["close"].columns.get_indexer(rows.sym); ri = idx.get_indexer(rows.date); ok = (ci >= 0) & (ri >= 0)
def take(D):
    v = np.full(len(rows), np.nan); A = D.reindex(index=idx, columns=B["close"].columns).to_numpy(float); v[ok] = A[ri[ok], ci[ok]]; return v
X = pd.DataFrame({k: take(v) for k, v in {**F, **{k: E[k] for k in ("dse_e","emove","emove_last","n_e")}}.items()}, index=C.index)
X = pd.concat([C, X], axis=1)
for w in (5, 21, 63, 252): X[f"ivrv{w}"] = np.log(X.ivx/X[f"rv{w}"])
# --- analysts
z = sf.analyst_features(pd.read_parquet("data/zacks.parquet")); z["sid"] = z.sym.map(sid); z = z.dropna(subset=["sid"]).astype({"sid":"int64"}).drop(columns="sym"); z["avail"] = z.avail.astype("datetime64[ns]")
r = X.reset_index().sort_values("date"); r = pd.merge_asof(r, z.sort_values("avail"), left_on="date", right_on="avail", by="sid", tolerance=pd.Timedelta(days=21)).drop(columns="avail")
su = sf.surprise_features(idx, cal, pd.read_parquet("data/eps_history.parquet")); su["sid"] = su.sym.map(sid); su = su.dropna(subset=["sid"]).astype({"sid":"int64"}).drop(columns="sym"); su["avail"] = su.avail.astype("datetime64[ns]")
r = pd.merge_asof(r, su.sort_values("avail"), left_on="date", right_on="avail", by="sid", tolerance=pd.Timedelta(days=100)).drop(columns="avail")
M = market_features(market.bars("adj", unlock), market.cboe(unlock)).add_prefix("m_"); M.index = M.index.astype("datetime64[ns]")
r = r.join(M[["m_vix","m_vix_ma10","m_vix_ts","m_vix_d5","m_vix_pct","m_breadth50","m_disp","m_abs_ratio","m_hyg_5","m_tlt_5","m_opex"]], on="date"); r = r.join(np.log(market.bars("adj", unlock).SPY).diff(5).rename("m_spy5"), on="date")
print("feature table", r.shape, f"{time.time()-t0:.0f}s", flush=True); r.to_parquet(f"data/stk_feat{tag}.parquet")
# --- trades joined to one primary exit
t = trades(until, f"data/stk_trades{tag}.parquet").merge(allm[["date","sid","b","rs","iv","spot","dte","skew","s3","s4","s5","s7"]], on=["date","sid","b"]); t = t[t.rs < .15]
H = np.full(len(t), 0, np.int8); G = np.full(len(t), np.nan); H1 = G.copy(); S1 = G.copy(); SY = G.copy()
for h in (5, 4, 7, 3):
    w = (H == 0) & t[f"g{h}"].notna().to_numpy(); H[w] = h; G[w] = t[f"g{h}"].to_numpy()[w]; H1[w] = t[f"hs{h}"].to_numpy()[w]; S1[w] = t[f"s{h}"].to_numpy()[w]; SY[w] = t[f"syn{h}"].to_numpy()[w]
t = t[["date","sid","b","st","cash","hs0","ml","mg","nd","nleg","rs","iv","spot","dte","skew"]].assign(H=H, g=G, hs1=H1, s1=S1, syn=SY); t = t[t.H > 0]
t = next_earnings(t, until, sess); t["ev"] = (t.de <= t.H).astype(np.int8); t = t.drop(columns=["react"])
# splits: parity spot ratio must agree with the split-adjusted return
a = B["close"]; k = r.set_index(["date","sid"]).index
c0 = pd.Series(take(a), index=pd.MultiIndex.from_frame(rows[["date","sid"]])); 
t["px0"] = c0.reindex(pd.MultiIndex.from_frame(t[["date","sid"]])).to_numpy(); t["exit"] = t.date + pd.to_timedelta(t.H, "D")
t["px1"] = c0.reindex(pd.MultiIndex.from_arrays([t.exit, t.sid])).to_numpy()
jump = np.log(t.s1/t.spot); real = np.log(t.px1/t.px0); bad = ((jump - real).abs() > .15) | (real.isna() & (jump.abs() > .35)); print("rows dropped as splits/corporate actions:", int(bad.sum()), "of", len(t))
t = t[~bad]; t.drop(columns=["px0","px1"]).to_parquet(f"data/stk_ml{tag}.parquet"); print("trade table", t.shape, t.H.value_counts().to_dict(), f"{time.time()-t0:.0f}s")
