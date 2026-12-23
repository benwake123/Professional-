"""Neighbouring settings around the chosen strategy, a different ETF, and the multiple-testing correction. Development years only."""
import itertools, json, numpy as np, pandas as pd
from joblib import Parallel, delayed
import optedge.strategy as S
from optedge import config
from optedge.backtest.account import stats
from optedge.backtest.costs import modernize, spread_table
from optedge.backtest.evaluate import deflated_sharpe
from optedge.data import chains
from optedge.features import regime
from optedge.backtest.structures import build_panel
cb = pd.read_parquet("data/cboe.parquet"); B = pd.read_parquet("data/bars.parquet"); B = B[B.date <= config.VALID_END]; RR = ["bull_rr_25_30_10", "bull_rr_35_35_10", "put_credit_35_10", "put_credit_30_15", "put_credit_20_10", "long_call_35", "long_call_50", "put_credit_40_20"]
def panel(s):
    ch = chains.load(s); spot = B[B.sym == s].set_index("date").close; modernize(ch, spot, spread_table(s)); return build_panel(ch, spot, structures=RR, buckets=("w1", "w2", "m1"), cross=1.0, commission=0.0, fees=.05)
PAN = {s: panel(s) for s in ("SPY", "QQQ", "IWM")}; dates = pd.DatetimeIndex(B[(B.sym == "SPY") & (B.date >= "2008-06-01")].date)
def classify_with(close, fresh, zthr, ma):
    l = np.log(close); sd = l.diff().rolling(63).std(); v = cb.vix.reindex(close.index).ffill(limit=3); v3 = cb.vix3m.reindex(close.index).ffill(limit=3); m = close.rolling(ma, min_periods=int(.75 * ma)).mean(); z = l.diff(5) / (sd * np.sqrt(5)); ts = np.log(v / v3); pan = (ts > 0) | (ts.isna() & (v / v.rolling(63).mean() > 1.22)); up = close > m
    s = pd.Series(np.select([pan, up & (z < zthr), up], ["panic", "dip", "up"], "down"), close.index); st = s.isin(["panic", "dip"]); return pd.DataFrame({"state": s.mask(st & (st.rolling(21, min_periods=1).sum() > fresh), "stale"), "vix": v})
def one(tag, syms=("SPY", "QQQ"), bucket="w2", trade=None, fresh=5, zthr=-1., ma=200, hold=5, size=None):
    parts = []
    for s in syms:
        c = B[B.sym == s].set_index("date").close; R = classify_with(c, fresh, zthr, ma); P = PAN[s]; P = P[(P.bucket == bucket) & (P.date >= "2008-06-01")].copy(); P["state"] = R.state.reindex(P.date).to_numpy(); P = P[P.struct == P.state.map(trade or S.TRADE)]
        for h in range(1, 8): P[f"V{h}"] = (P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8)
        parts.append(P)
    D = pd.concat(parts, ignore_index=True).sort_values(["date", "sym"]).reset_index(drop=True); eq, L = S.simulate(D, dates, S.Spec(risk=.02, cap_total=.3, size=size or S.SIZE, syms=tuple(syms)), np.full(len(D), hold)); r = eq.pct_change().dropna(); return {**tag, "Sharpe": stats(eq)["Sharpe"], "CAGR%": stats(eq)["CAGR%"], "maxDD%": stats(eq)["maxDD%"], "avg r%": 100 * L.r.mean(), "win%": 100 * (L.r > 0).mean(), "n": len(L), "skew": r.skew(), "kurt": r.kurt() + 3, "T": len(r)}
J = [({"what": "CHOSEN (fixed 5-day exit)", "value": "-"}, {})]
J += [({"what": "fresh limit", "value": k}, {"fresh": k}) for k in (3, 4, 6, 7, 8)] + [({"what": "dip threshold", "value": z}, {"zthr": z}) for z in (-.7, -.85, -1.15, -1.3)] + [({"what": "trend average", "value": m}, {"ma": m}) for m in (100, 150, 175, 225, 250)] + [({"what": "hold", "value": h}, {"hold": h}) for h in (3, 4, 6, 7)] + [({"what": "expiry", "value": b}, {"bucket": b}) for b in ("w1", "m1")]
for nm, tr in {"all risk reversal 25/30/10": dict.fromkeys(("panic", "dip", "stale", "up"), "bull_rr_25_30_10"), "all risk reversal 35/35/10": dict.fromkeys(("panic", "dip", "stale", "up"), "bull_rr_35_35_10"), "all put spreads 35/10": dict.fromkeys(("panic", "dip", "stale", "up"), "put_credit_35_10"), "all put spreads 30/15": dict.fromkeys(("panic", "dip", "stale", "up"), "put_credit_30_15"), "all 35-delta calls": dict.fromkeys(("panic", "dip", "stale", "up"), "long_call_35")}.items(): J.append(({"what": "structure", "value": nm}, {"trade": tr}))
J += [({"what": "ETF", "value": s}, {"syms": (s,)}) for s in ("SPY", "QQQ", "IWM")]
T = pd.DataFrame(Parallel(n_jobs=8, prefer="threads")(delayed(one)(a, **k) for a, k in J)); print(T.drop(columns=["skew", "kurt", "T"]).round(2).to_string(index=False)); n = T[~T.what.isin(["ETF"])]; print(f"\nneighbours: Sharpe min {n.Sharpe.min():.2f}, median {n.Sharpe.median():.2f}, max {n.Sharpe.max():.2f}; share positive {100 * (n.Sharpe > 0).mean():.0f}%")
T.astype({"value": str}).to_parquet("data/robust.parquet")
