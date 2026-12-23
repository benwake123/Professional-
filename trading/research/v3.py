"""Trade list of the third version, for every period, on one code path.
  calls    SPY and QQQ, score >= .5, bought at the close of the first or second session of the week, out after three sessions at most and never held over a weekend; double size when
           60/40 funds hold unusually few stocks (optedge/filter/flows.py), instead of the sizes by score of version 2
  spreads  unchanged from version 2
  bonds    TLT calls bought at the close three sessions before the last one of the month, sold at the last close; TLT puts bought at that close and sold five sessions later, but only
           after months in which stocks were ahead of bonds on the 15th session
`version=2` gives the old rules on the same data, for comparison. Prices: model until 2010, real quotes 2011-2025 (TLT: model on VXTLT), real quotes contract by contract in 2026 (real26)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from bench import *; from s155_week_rule import week; from s146_tlt_calls import Tlt; from optedge.filter import flows
LV = {2: {"careful": (.004, .05, .25, 0.), "standard": (.0075, .08, .4, 0.), "aggressive": (.0125, .1, .5, 0.)}, 3: {"careful": (.01, .05, .25, .05, .02), "standard": (.019, .08, .4, .10, .04), "aggressive": (.03, .1, .5, .15, .06)}}      # calls per unit, margin per spread, cap of all spreads, bond calls, bond puts
BOND = dict(before=3, after=5, delta=.65, want=16, target=1., stop=.75); LIFT, HALF = .05, .015 / 88; FULL = .67
FILES = {"dev": ("2022-12-31", "data/score_final.pkl", "data/real_grid.parquet"), "2023": ("2025-12-31", "data/final_2023.pkl", "data/real_2023.parquet"), "2026": ("2026-12-21", "data/final_2026.pkl", "data/real_2026.parquet")}


class World(Bench):
    """The bench for one of three data sets: "dev" (until 2022), "2023" (2023-2025) and "2026"."""
    def __init__(self, which="dev"):
        until, sc, panel = FILES[which]; self.which = which; self.B = Book(until=until); self.D = self.B.dates; x = pd.read_pickle(sc); q, d = x if isinstance(x, tuple) else (x["score"], x["dates"]); self.sc = {s: pd.Series(q[s], d).reindex(self.D).fillna(-1.).to_numpy() for s in ("SPY", "QQQ")}; self.P = panels(panel, self.D); self.dow = self.D.dayofweek.to_numpy(); self.yr = self.D.year.to_numpy(); self._c = {}; self.until = until; self._b = None; self.hunger, self.lead = funds(until); self.size = np.where(self.hunger.reindex(self.D).fillna(0).to_numpy() >= FULL, 2., 1.)

    def bonds(self):
        """Every bond trade for one unit of `share` = 1 (the whole account); scaled later. Column right: 1 = call, -1 = put."""
        if self._b is None: self._b = bonds26(self) if self.which == "2026" else bonds_model(self)
        return self._b

    def trades(self, version, real, level="standard", calls=None, bond=True):
        if version == 2: return self.standard(real)
        call, spread, cap, up, down = LV[version][level]
        i, left = week(self.D); on = lambda z, w: (z >= .5) & (i < 2) & (left >= 1)
        if self.D[-1].dayofweek < 4 and left[-1] == 0: k = self.D.isocalendar().week.to_numpy(); left = left + np.where((k == k[-1]) & (self.yr == self.yr[-1]), still(self.D[-1]), 0)      # the last week of the data is not over yet
        ex = []
        if bond: t, p = self.bonds(); ex = [(t.assign(units=t.units * np.where(t.right > 0, up, down) / (call / .0075)).drop(columns=["right", "strike", "expiry", "iv"], errors="ignore"), p)]      # units are relative to the share of one call
        return self.standard(real, call_on=on, call=dict(hold=np.maximum(np.minimum(left, 3), 1)) | (calls or {}), call_units=self.size, steps=(), extra=ex)


def still(last):
    from optedge.live.clock import is_session
    return sum(is_session((last + pd.Timedelta(days=k)).date()) for k in range(1, 5 - last.dayofweek))


def funds(until):
    """(hunger, lead) of the mixed funds: S&P 500 against IEF and TLT with dividends; before 2002 bond returns from the 10-year yield."""
    from s144_bond_cycle import dur
    X = pd.read_parquet("data/index_long.parquet"); s = X[(X.sym == "SPX") & (X.date <= until) & (X.date >= "1985-01-01")].set_index("date").close; A = pd.read_parquet("data/r3_assets.parquet"); q = lambda k: A[(A.sym == k) & (A.date <= until)].set_index("date").adj_close.astype(float); y = pd.read_parquet("data/r3_yields.parquet")[:"2003-12-31"].DGS10.dropna(); old = (-dur(y.shift(), 10) * y.diff() / 100 + y.shift() / 100 / 252).reindex(s.index); ief = q("IEF").pct_change().reindex(s.index).combine_first(old).fillna(0); return flows.hunger(flows.gap(s, (1 + ief).cumprod())), flows.lead(s, q("TLT"))


def month_ends(D):
    """Row of the last session of every month; the month under way counts only if its last session is in the data."""
    from optedge.live.clock import is_session
    last = np.r_[D.month[1:] != D.month[:-1], False]; e = D[-1]; rest = pd.date_range(e + pd.Timedelta(days=1), e + pd.offsets.MonthEnd(0)) if e.day < e.days_in_month else []; last[-1] = not any(is_session(x.date()) for x in rest); return np.flatnonzero(last)


def ends(p, cost, target, stop):
    """First close at which the target or the stop is reached, else the last one."""
    k = np.flatnonzero((p >= target * cost) | (p <= -stop * cost)); return (k[0] + 1) if len(k) else len(p)


def windows(b, D, o):
    """(right, row of the entry, row of the last exit) of every bond trade."""
    for e in month_ends(D):
        yield 1, e - o["before"], e
        if b.lead.get(D[e], -1.) > 0: yield -1, e, e + o["after"]


def bonds_model(b, lift=LIFT, half=HALF, **o):
    """TLT options at model prices: VXTLT times the smile of early 2026, volatility 5% of the index dearer to be careful, spread as in 2026."""
    o = BOND | o; T = Tlt(b.until, lift=lift, half=half); pos = b.D.get_indexer(T.D); rows, paths = [], []
    for right, i, e in windows(b, T.D, o):
        if i < 0 or e >= len(T.D) or not np.isfinite(T.v[i]) or pos[i] < 0 or pos[e] < 0: continue
        lo = (T.D[e] - T.D[i]).days + 3; f = [x for x in T.fri if lo <= (x - T.D[i]).days]; exp = min(f, key=lambda x: abs((x - T.D[i]).days - o["want"])); K = T.strike(i, exp, o["delta"], right); h = half * T.S[i]; cost = T.price(i, K, exp, right) + h; p = np.array([max(T.price(t, K, exp, right) - h, 0.) - cost for t in range(i + 1, e + 1)]); n = ends(p, cost, o["target"], o["stop"]); x = 88. / T.S[i]; rows.append(bond_row(pos[i], n, cost * x, right)); paths.append(np.r_[100 * p[:n] * x, np.zeros(H - n)])
    return pd.DataFrame(rows), np.array(paths)


def bond_row(day, n, cost, right): return {"day0": day, "day1": day + n, "sym": "TLT", "kind": CALL, "units": 1 / .0075, "score": 2., "cost": 100 * cost, "credit": 100 * cost, "right": right}


def bonds26(b, start="2026-01-02", **o):
    """The same trades of 2026 on real quotes: contract picked by the live program's code, followed at its own bid."""
    from optedge.live import desk; from optedge.rules import Engine
    o = BOND | o; M = b.markets["TLT"]; rows, paths = [], []
    for right, i, e in windows(b, b.D, o):
        if i < 0 or e >= len(b.D) or b.D[i] < pd.Timestamp(start) or b.D[i] not in M.C: continue
        d, x = b.D[i], b.D[e]; eng = Engine("bonds", "Bond", ((1, right, o["delta"], 1),), (o["want"], 5, 40), o["target"], o["stop"], "premium", e - i); lo = (x - d).days + 3; c = M.C[d]; f = [q for q in c.listed if q.weekday() == 4 and (pd.Timestamp(q) - d).days >= lo] or [q for q in c.listed if (pd.Timestamp(q) - d).days >= lo]; exp = min(f, key=lambda q: abs((pd.Timestamp(q) - d).days - o["want"])); got = M.open(d, eng, exp)
        if got is None: continue
        legs, k, ex = got; p = pd.Series(M.follow(d, legs, k, ex, e - i)).bfill().to_numpy(); n = ends(p, k["maxloss"], o["target"], o["stop"]); rows.append(bond_row(i, n, k["maxloss"], right) | {"strike": legs[0]["strike"], "expiry": ex, "iv": legs[0]["iv"]}); paths.append(np.r_[100 * p[:n], np.zeros(H - n)])
    return pd.DataFrame(rows), np.array(paths)


def panel26(end, unlock=None, start="2026-01-02"):
    """Both stock trades opened on every evening of 2026, marked on real quotes, in the format of the archive panels."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex: P = pd.concat(ex.map(_panel26, [(s, start, end, unlock) for s in ("SPY", "QQQ")])); return P
def _panel26(a):
    from real26 import Market; from optedge.rules import CALLS, SPREADS; s, start, end, unlock = a; M = Market(s, "2026-01-01", end, unlock); out = []
    for d in M.days:
        for eng, k, w in ((CALLS, "call_20", "w3"), (SPREADS, "ps_10_3", "w1")):
            x = M.open(d, eng)
            if x is None: continue
            legs, c, e = x; v = pd.Series(M.follow(d, legs, c, e, 10)).bfill().to_numpy(); out.append({"date": d, "sym": s, "struct": k, "bucket": w, "dte": (pd.Timestamp(e) - d).days, "entry": c["entry"], "maxloss": c["maxloss"], "spot": TODAY[s], **{f"pnl{h + 1}": v[h] for h in range(10)}})      # spot = today's: prices of 2026 are not rescaled
    return pd.DataFrame(out)


def account(b, T, P, a, z, level, version=3, start=100_000., tail=12):
    call, spread, cap = LV[version][level][:3]; i0, i1 = b.D.searchsorted(a), min(b.D.searchsorted(z, "right") + tail, len(b.D)); m = ((T.day0 >= i0) & (T.day0 < b.D.searchsorted(z, "right")) & (T.day1 < i1)).to_numpy(); t = T[m].copy(); t["day0"] -= i0; t["day1"] -= i0; return simulate(t.reset_index(drop=True), P[m], b.D[i0:i1], start=start, call_share=call, spread_share=spread, cap_premium=.45, cap_spread=cap, cap_total=.95, stretch=3.)


if __name__ == "__main__":
    # must give the numbers of the bench (s162, standard b) apart from the new take profit and stop of the bonds
    b = World("dev"); rows = []
    for v in (2, 3):
        for lv in LV[v]:
            o = {"version": v, "level": lv}
            for era, (real, a, z) in {"M 2004-10": (False, "2004-02-02", "2010-12-31"), "R 2011-22": (True, "2011-01-03", "2022-12-23")}.items(): e, X, _ = account(b, *b.trades(v, real, lv), a, z, lv, v); s = stats(e, X); o |= {f"CAGR {era}": 100 * s["CAGR"], f"SR {era}": s["Sharpe"], f"fall {era}": 100 * s["maxdd"], f"n/yr {era}": s["trades/yr"]}
            rows.append(o)
    show(rows)
