"""Round three test bench. Builds the trades of any variant of the two engines (plus further ones), runs the whole account, and compares variants AT EQUAL RISK:
every variant is scaled until its daily returns have the same yearly volatility, so nothing looks better just because it bets more.
Model quotes 1998-2010, real quotes 2011-2022. Nothing after 2022 is touched here."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *
VOL = .45                                                   # the traded version has about 45% a year in 2011-2022
ERA = {"M": (False, "1998-01-02", "2010-12-31"), "R": (True, "2011-01-03", "2022-12-23")}
CALL0 = dict(kind=CALL, struct=20, dte=21, bucket="w3", exits=(.5, .6), hold=5)
SPREAD0 = dict(kind=SPREAD, struct=(10, 3), dte=7, bucket="w1", exits=(.9, 2.), hold=10)


class Bench:
    def __init__(self, score="data/score_final.pkl"):
        self.B = Book(); self.sc, d = pd.read_pickle(score); assert d.equals(self.B.dates); self.P = panels(dates=self.B.dates); self.D = self.B.dates; self.dow = self.D.dayofweek.to_numpy(); self.yr = self.D.year.to_numpy(); self._c = {}

    def results(self, s, real, kind, struct, dte, bucket, exits, holds=tuple(range(1, 11))):
        """P&L marks, result and exit session for every day and every maximal hold in `holds`."""
        k = (s, real, kind, struct, dte, bucket, exits)
        if k not in self._c:
            B = self.B; px = B.ohlc[lab.INDEX[s]].close.reindex(B.dates).to_numpy()
            if real: p = self.P[s, f"call_{struct}" if kind == CALL else f"ps_{struct[0]}_{struct[1]}", bucket]; V = p[PNL].to_numpy(float); ml = p.maxloss.to_numpy(float); u = ml if kind == CALL else np.abs(p.entry.to_numpy(float)); scale = TODAY[s] / p.spot.to_numpy(float); slip = 0.
            else: V4, E, ml, _, _ = B.T[s].paths(CALL_LEG(struct) if kind == CALL else SPREAD_LEGS(*struct), dte, H=H); V = V4[:, :, 3].astype(float); u = np.abs(E); scale = TODAY[s] / px; slip = .02 if kind == CALL else .1
            m = len(holds); R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), np.nan_to_num(u), np.full(m, exits[0]), np.full(m, exits[1]), np.array(holds), np.ones(m, int), slip, np.ones(m, int)); self._c[k] = V, R.astype(float), X.astype(int), ml, u, scale
        return self._c[k]

    def engine(self, s, real, on, units, cap=5, kind=CALL, struct=20, dte=21, bucket="w3", exits=(.5, .6), hold=5):
        """Trades of one engine and ETF. on: bool per day; units: size multiple per day; hold: sessions, a number or one per day."""
        V, R, X, ml, u, scale = self.results(s, real, kind, struct, dte, bucket, exits); n = len(self.D); j = np.arange(n); h = np.broadcast_to(np.asarray(hold), n).astype(int) - 1; r, x = R[j, h], X[j, h]; ok = on & np.isfinite(r) & np.isfinite(ml) & (x > 0) & (np.broadcast_to(units, n) > 0); ends, keep = [], []
        for i in np.flatnonzero(ok):
            ends = [e for e in ends if e > i]
            if len(ends) < cap: ends.append(i + x[i]); keep.append(i)
        i = np.array(keep, int); xi = x[i]; P = V[i].copy(); P[np.arange(len(i)), xi - 1] = r[i]; P = np.where(np.isfinite(P), P, 0.); P = np.maximum(P, -1.02 * ml[i, None])
        return pd.DataFrame({"day0": i, "day1": i + xi, "sym": s, "kind": kind, "units": np.broadcast_to(units, n)[i].astype(float), "score": self.sc[s][i] if s in self.sc else 0., "cost": 100 * ml[i] * scale[i], "credit": 100 * np.abs(u[i]) * scale[i]}), 100 * P * scale[i, None]

    def standard(self, real, call=None, spread=None, call_units=None, spread_units=None, call_on=None, spread_on=None, cut=.5, steps=(.67, .8), syms=("SPY", "QQQ"), extra=()):
        """The two engines. call_on / spread_on: function (score, weekday) -> bool per day; default score >= cut and score < cut."""
        out = []; w = self.dow
        for s in syms:
            z = self.sc[s]; u = 1. + (sum(.5 * (z >= c) for c in (.67, .8)) if steps == "half" else sum((z >= c).astype(float) for c in steps)); a = (z >= cut) if call_on is None else call_on(z, w); b = ((z >= 0) & (z < cut)) if spread_on is None else spread_on(z, w)
            out.append(self.engine(s, real, a & (z >= 0), u * (1. if call_units is None else call_units), **CALL0 | (call or {}))); out.append(self.engine(s, real, b & (z >= 0), 1. if spread_units is None else spread_units, **SPREAD0 | (spread or {})))
        return merge(out + list(extra))

    def account(self, T, P, era, lam=1., shares=(.0075, .08), caps=(.45, .4, .95), start=100_000.):
        real, a, b = ERA[era]; i0, i1 = self.D.searchsorted(a), self.D.searchsorted(b, "right"); m = ((T.day0 >= i0) & (T.day0 < i1)).to_numpy(); t = T[m].copy(); t["day0"] -= i0; t["day1"] -= i0; D = self.D[i0:i1 + 12]; k = (t.day1 < len(D)).to_numpy()
        return simulate(t[k].reset_index(drop=True), P[m][k], D, start=start, call_share=shares[0] * lam, spread_share=shares[1] * lam, cap_premium=min(caps[0] * max(lam, 1), .8), cap_spread=min(caps[1] * max(lam, 1), .8), cap_total=caps[2], stretch=3.)

    def equal_risk(self, T, P, era, vol=VOL, **k):
        lo, hi = .15, 4.
        for _ in range(11):
            m = np.sqrt(lo * hi); e = self.account(T, P, era, m, **k)[0]; v = e.pct_change().std() * np.sqrt(252)
            if v > vol: hi = m
            else: lo = m
        return e, m

    def row(self, name, make):
        """make(real) -> (trades, paths). One line of results."""
        o = {"variant": name}
        for era, (real, *_r) in ERA.items():
            T, P = make(real); e, X, _ = self.account(T, P, era); s = stats(e, X); q, lam = self.equal_risk(T, P, era); z = stats(q); r = e.pct_change().fillna(0); y = r.index.year; sh = lambda x: x.mean() / x.std() * 252 ** .5
            o |= {f"SR {era}": s["Sharpe"], f"CAGR {era}": 100 * s["CAGR"], f"fall {era}": 100 * s["maxdd"], f"same risk {era}": 100 * z["CAGR"], f"its fall {era}": 100 * z["maxdd"]}
            if era == "R": o |= {"SR 11-16": sh(r[y <= 2016]), "SR 17-22": sh(r[y >= 2017]), "worst day": 100 * s["worst_day"], "n/yr": s["trades/yr"], "win%": 100 * s["win"]}
        return o


def merge(parts):
    parts = [p for p in parts if len(p[0])]; T = pd.concat([p[0] for p in parts]).reset_index(drop=True); P = np.vstack([p[1] for p in parts]); o = np.lexsort((T.kind, -T.score.to_numpy(), T.day0)); return T.iloc[o].reset_index(drop=True), P[o]
def show(rows): pd.set_option("display.width", 260); print(pd.DataFrame(rows).round(2).to_string(index=False))
