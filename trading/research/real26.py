"""2026 on real quotes. Every evening's full option chain (chains26), read through the live program's own code: it picks the expiry and strikes, and every trade is then followed contract by contract
at the prices one could really have sold at. `quality` looks only at January and February 2026 and prints no results of trades."""
import sys, json, numpy as np, pandas as pd; from datetime import date
sys.path.insert(0, "research")
from chains26 import load, closes; from optedge.live import desk; from optedge.live.quotes import Chain, clean; from optedge.live.clock import ET; from datetime import datetime
from optedge.rules import CALLS, SPREADS
def rates(): h = pd.read_parquet("data/index_long.parquet") if False else None; import pandas as pd; t = pd.read_parquet("data/treasury.parquet")["3_month"].astype(float); return np.log1p(t / 100)
class Market:
    """The evenings of one ETF as the live program would have seen them."""
    def __init__(self, sym, start="2026-01-01", end="2026-02-27", unlock=None):
        Q = load(sym, start, end, unlock=unlock).rename(columns={"e": "expiry"}); Q["days"] = Q.dte; Q["symbol"] = ""; self.sym = sym; self.px = closes([sym])[sym].dropna(); self.C = {}; self.listed = {}
        for d, q in Q.groupby("date"):
            t = q.assign(expiry=q.expiry.dt.date); near = t[(t.k / t.spot - 1).abs() < .03]
            if near.empty or near.ask.gt(0).mean() < .7: continue                          # an evening whose quotes were already wiped
            self.C[d] = Chain(sym, d.date(), float(t.spot.iloc[0]), datetime(d.year, d.month, d.day, 16, tzinfo=ET), clean(t), sorted(t.expiry.unique()))
        self.days = pd.DatetimeIndex(sorted(self.C)); self.sessions = self.px.index[(self.px.index >= start) & (self.px.index <= end)]; r = rates(); self.rate = r.reindex(self.sessions, method="ffill").fillna(.036)
    def open(self, d, eng, expiry=None):
        """(legs, costs) of the trade the live program would open at the close of day d, or None."""
        c = self.C.get(d)
        if c is None: return None
        e = expiry or desk.pick_expiry(c.listed, c.session, eng)
        if e is None or not (c.table.expiry == e).any(): return None
        legs = desk.find_legs(self.sym, eng, c, e, float(self.rate[d]))
        if legs is None: return None
        k = desk.costs(legs, desk.net_prices(legs)[1]); return (legs, k, e) if k["maxloss"] > .02 and not (eng is SPREADS and k["entry"] < desk.SMALLEST) else None
    def follow(self, d, legs, k, e, n):
        """Profit per share at each of the next n closes; missing evenings are NaN, after expiry the settled value."""
        i = self.sessions.get_loc(d); out = np.full(n, np.nan); t = {"legs": legs}
        for h in range(1, n + 1):
            if i + h >= len(self.sessions): break
            x = self.sessions[i + h]
            if x.date() >= e: out[h - 1:] = k["entry"] + desk.settle(t, float(self.px[:pd.Timestamp(e)].iloc[-1])); break
            if x in self.C: v = desk.mark(t, self.C[x], float(self.rate[x])); out[h - 1] = np.nan if v is None else k["entry"] + v["sell"]
        return out
if __name__ == "__main__":
    vix = pd.read_parquet("data/cboe.parquet"); print("columns", vix.columns.tolist()[:6]); from s145_tlt_smile import vol_index
    for s, idx in (("SPY", "VIX"), ("QQQ", "VXN"), ("TLT", "VXTLT")):
        M = Market(s); v = vol_index(idx); rows = []; miss = [d.strftime("%m-%d") for d in M.sessions if d not in M.C and d >= M.days[0]]
        for d in M.days:
            r = {"date": d}
            for eng in ((CALLS, SPREADS) if s != "TLT" else (CALLS,)):
                x = M.open(d, eng)
                if x is None: r[eng.key] = None; continue
                legs, k, e = x; r[eng.key] = 1; g = legs[0]; r |= {f"{eng.key} days": g["days"], f"{eng.key} delta": abs(g["delta"]), f"{eng.key} iv/index": g["iv"] / (v[:d].iloc[-1] / 100), f"{eng.key} spread %": 100 * (g["ask"] - g["bid"]) / (.5 * (g["ask"] + g["bid"])), f"{eng.key} spread $": g["ask"] - g["bid"], f"{eng.key} cost/spot %": 100 * k["maxloss"] / M.px[d], f"{eng.key} credit": k["entry"]}
                n = sum(np.isfinite(M.follow(d, legs, k, e, 4))); r[f"{eng.key} next 4 closes quoted"] = n
            rows.append(r)
        D = pd.DataFrame(rows).set_index("date"); print(f"\n{s}: {len(M.days)} evenings from {M.days[0].date()}, missing {miss}"); print(D.astype(float).describe(percentiles=[.5]).loc[["count", "min", "50%", "max"]].round(2).T.to_string())
