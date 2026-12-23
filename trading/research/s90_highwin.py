"""Second round. Can almost every trade win AND the average still be positive after costs?
Put credit spreads (and lizards / condors) at many deltas, widths and expiries, by market state. 1991-2010 rebuilt quotes, 2011-2022 real quotes."""
import sys, time, itertools, numpy as np, pandas as pd
import importlib.util, io, contextlib
from optedge import config
from optedge.backtest import structures as st
from optedge.backtest.costs import modernize, spread_table
from optedge.data import chains
from optedge.features.regime import FRESH_MAX, classify
spec = importlib.util.spec_from_file_location("rebuilt", "research/s74_rebuilt_years.py"); R = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(R)
S = {}
for a, b in itertools.product((.10, .15, .20, .25, .30, .35), (.03, .05, .10)):
    if b < a - .04: S[f"pcs_{int(100 * a):02d}_{int(100 * b):02d}"] = [(-1, -1, a, 1), (1, -1, b, 1)]
for a, c in ((.15, .10), (.20, .10), (.20, .15), (.30, .15)): S[f"ic_{int(100 * a)}_{int(100 * c)}"] = [(-1, -1, a, 1), (1, -1, .05, 1), (-1, 1, c, 1), (1, 1, .03, 1)]
S["bwb_30_15_05"] = [(1, -1, .30, 1), (-1, -1, .15, 2), (1, -1, .05, 1)]; S["bwb_40_20_05"] = [(1, -1, .40, 1), (-1, -1, .20, 2), (1, -1, .05, 1)]; S["cds_80_60"] = [(1, 1, .80, 1), (-1, 1, .60, 1)]; S["cds_80_35"] = [(1, 1, .80, 1), (-1, 1, .35, 1)]; S["cds_70_35"] = [(1, 1, .70, 1), (-1, 1, .35, 1)]
st.STRUCTURES.update(S); BK = ("w1", "w2", "m1"); t0 = time.time()
def real(sym):
    ch = chains.load(sym, since="2010-12-15"); spot = R.etf[sym]; modernize(ch, spot, spread_table(sym)); return st.build_panel(ch, spot, structures=list(S), buckets=BK, cross=1.0, commission=0.0, fees=.05), spot
def rebuilt(sym):
    px = R.idx["SPX" if sym == "SPY" else "NDX"]; out = []
    for a, b in (("1990-12-01", "1997-12-31"), ("1997-12-15", "2004-12-31"), ("2004-12-15", "2011-01-31")):
        ch = R.chain(sym, px, R.C[sym], a, b); modernize(ch, px, spread_table(sym)); out.append(st.build_panel(ch, px, structures=list(S), buckets=("w1", "w2"), cross=1.0, commission=0.0, fees=.05))
    P = pd.concat(out).drop_duplicates(["date", "struct", "bucket"], keep="last"); return P[(P.date >= "1991-01-01") & (P.date <= "2010-12-31")], px
parts = []
for nm, f in (("real", real), ("rebuilt", rebuilt)):
    for sym in ("SPY", "QQQ"):
        P, px = f(sym); r = classify(px, R.cb.vix, R.cb.vix3m, FRESH_MAX); P["state"] = r.state.reindex(P.date).to_numpy(); P["src"] = nm; P["era"] = np.where(P.date < "2001", "91-00", np.where(P.date < "2011", "01-10", np.where(P.date < "2017", "11-16", "17-22"))); parts.append(P); print(nm, sym, len(P), f"{time.time() - t0:.0f}s", flush=True)
D = pd.concat(parts, ignore_index=True); D = D[(D.maxloss > .02)]; D.to_parquet("data/hw.parquet")
