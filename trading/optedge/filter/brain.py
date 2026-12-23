"""The filter, running: keeps the long history, retrains once a year, and scores the newest day whenever prices change."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..rules import CUT, SYMS, engine_for
from . import flows, monthend
from .gate import FIRST, KINDS, LEAST, NAMES, RANK, Year, explain, rank, table, train
from .history import BONDS, link, merge, pack
from .lookalike import LOOK, Trade, forecast
from .tape import tapes
from .words import GROUPS, INPUTS, show

SPREADS = {s: np.array(t) for s, t in json.loads((Path(__file__).resolve().parents[1] / "models" / "spreads.json").read_text()).items()}


@dataclass
class Mind:
    """What the filter thinks at one moment."""
    session: date
    asof: datetime
    D: pd.DataFrame                        # inputs, percentile votes and score, one row per ETF and day
    P: pd.DataFrame                        # raw votes, same rows
    year: Year
    tapes: dict
    raw: pd.DataFrame                      # price history
    _why: dict = field(default_factory=dict)

    @cached_property
    def flow(self) -> dict | None:
        """What the 60/40 funds have to do (flows.py). None when the prices of the bond ETFs are missing or old."""
        s = self.closes("SPX"); b = [self.closes(k) for k in BONDS]; return flows.today(s[s.index >= b[0].index[0]], *b) if all(len(x) for x in b) else None

    @cached_property
    def around(self) -> dict | None:
        """How long bonds moved around the ends of past months."""
        return monthend.picture(self.closes("TLT"), self.leads) if len(self.leads) else None

    @cached_property
    def leads(self) -> pd.Series: return flows.lead(self.closes("SPX"), self.closes("TLT"))

    @cached_property
    def rows(self) -> dict[str, pd.DataFrame]: return {s: g for s, g in self.D.groupby("sym")}

    def row(self, sym: str) -> pd.Series: return self.rows[sym].iloc[-1]
    def score(self, sym: str) -> float: return float(self.row(sym).score)
    def closes(self, sym: str) -> pd.Series: return self.raw[self.raw.sym == sym].set_index("date").close

    def _inputs(self, sym: str, year: Year, rows: np.ndarray):
        """(shown inputs, value, how unusual in standard deviations, push by model) for rows of one ETF."""
        cols, x, _, C = explain(year, self.D, self.P, rows); X = self.rows[sym][cols].astype(float); at = np.searchsorted(self.rows[sym].index.to_numpy(), rows); Z = ((X - X.rolling(RANK, min_periods=LEAST).mean()) / X.rolling(RANK, min_periods=LEAST).std().replace(0, np.nan)).iloc[at].fillna(0).clip(-4, 4).to_numpy(); keep = [i for i, c in enumerate(cols) if c != "is_iwm"]; return [cols[i] for i in keep], x[:, keep], Z[:, keep], C[:, keep]

    def why(self, sym: str) -> list[dict]:
        """Every input with its value, how unusual it is, and how far it pushed today's vote (positive = towards calls)."""
        if sym not in self._why:
            cols, x, z, C = self._inputs(sym, self.year, self.rows[sym].index.to_numpy()[-1:]); self._why[sym] = sorted(({"key": c, "label": INPUTS[c][0], "group": GROUPS[INPUTS[c][1]], "text": show(c, x[0, i]), "odd": float(z[0, i]), "push": float(C[0, i].mean()), "by": [float(v) for v in C[0, i]]} for i, c in enumerate(cols)), key=lambda w: -abs(w["push"]))
        return self._why[sym]

    def replay(self, sym: str, year: Year) -> dict:
        """One past year as the filter saw it, day by day."""
        q = self.rows[sym]; k = q.date.dt.year == year.year; cols, _, z, C = self._inputs(sym, year, q.index.to_numpy()[k.to_numpy()]); r = lambda a, n: np.round(a, n).tolist(); h = self.tapes[sym].P[k.to_numpy(), 3]; return {"keys": cols, "labels": [INPUTS[c][0] for c in cols], "groups": [GROUPS[INPUTS[c][1]] for c in cols], "score": r(q.score[k].fillna(.5).to_numpy(), 3), "votes": r(q.loc[k, list(KINDS)].fillna(.5).to_numpy(), 2), "odd": r(z, 1), "push": r(C.mean(axis=2), 2), "price": r(h, 2)}

    def forecast(self, sym: str, spot: float, trade: Trade) -> dict:
        if sym not in self.rows: return monthend.forecast(self.closes(sym), self.leads, float(np.log1p(self.closes("RATE").iloc[-1] / 100)), spot, trade)
        q = self.rows[sym]; return forecast(self.tapes[sym], q[list(LOOK)], len(q) - 1, spot, trade)

    def view(self, sym: str) -> dict:
        """Everything the page shows about one ETF."""
        r = self.row(sym); c = self.closes(sym); v = self.closes("VIX"); return {"sym": sym, "score": self.score(sym), "engine": engine_for(self.score(sym)).key, "votes": [{"key": k, "name": NAMES[k], "value": float(r[k])} for k in KINDS], "why": self.why(sym), "close": float(c.iloc[-1]), "change": float(c.iloc[-1] / c.iloc[-2] - 1), "vix": float(v.iloc[-1]), "vix_change": float(v.iloc[-1] / v.iloc[-2] - 1), "models": {"year": self.year.year, "rows": self.year.rows, "last": self.year.last}}

    def past(self, sym: str, n: int = 260) -> list[dict]:
        c = self.closes(sym); q = self.rows[sym].iloc[-n:]; return [{"d": d.strftime("%Y-%m-%d"), "close": round(float(c.get(d, np.nan)), 2), "score": round(float(x), 3), "calls": bool(x >= CUT)} for d, x in zip(q.date, q.score)]


class Brain:
    def __init__(self, path: Path): self.path = Path(path); self.raw = None; self.day = None; self.votes = None; self.years: dict[int, Year] = {}; self.mind: Mind | None = None

    def load(self, source, session: date, done: date) -> None:
        """History up to `done`: downloaded the first time (about 2 MB), topped up with official closes once per session."""
        if self.day == session: return
        try: self.raw = source.history(self.path, done)
        except Exception:
            if self.raw is None: raise                                               # with an older copy in memory the newest prices fill the gap
        self.day = session

    @property
    def newest(self) -> date:
        """The last finished session that the history has for both indices and both ETFs."""
        return self.raw[self.raw.sym.isin(["SPX", "NDX", *SYMS])].groupby("sym").date.max().min().date()

    def see(self, prices) -> Mind:
        """Score the newest day: finished sessions come from the history, later ones from `prices`. The first call trains one set of models per year (a few seconds); later calls reuse them."""
        have = self.raw[self.raw.date <= pd.Timestamp(prices.session)]; raw = merge(link(prices.table, have), have); h = pack(raw); T = tapes(h, SPREADS, syms=SYMS); D = table(h, T); now = prices.session.year; key = pd.MultiIndex.from_frame(D[["date", "sym"]]); P = pd.DataFrame(np.nan, D.index, list(KINDS)); yr = D.date.dt.year; X = D[[c for c in D.columns if c not in ("date", "state", "sym", "y")]]
        first = max(FIRST, int(yr.min()) + 4); need = [y for y in range(first, now + 1) if y not in self.years]
        if need:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(6) as ex: self.years |= dict(zip(need, ex.map(lambda y: train(D, y), need)))
            self.votes = None
        if self.votes is None:
            for y in range(first, now): k = (yr == y).to_numpy(); P.loc[k] = self.years[y].predict(X[k]).to_numpy()
            self.votes = P.set_axis(key)[(yr < now).to_numpy()]
        else: P = self.votes.reindex(key).set_axis(D.index)
        k = (yr == now).to_numpy(); P.loc[k] = self.years[now].predict(X[k]).to_numpy(); R = rank(D, P)
        if not np.isfinite(R.score.iloc[-len(SYMS):]).all(): raise ValueError("The filter has no score for the newest day.")
        self.mind = Mind(prices.session, prices.asof, pd.concat([D, R], axis=1), P, self.years[now], T, raw); return self.mind
