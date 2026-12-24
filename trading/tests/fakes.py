"""A small made-up market, a filter that says what it is told, and a make-believe Alpaca, so the live system can be tested without a network."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from optedge.live import clock
from optedge.live.quotes import Chain, Prices, clean, occ_symbol
from optedge.pricing.black_scholes import price_one

START = date(2026, 6, 1)                           # a Monday


class Market:
    """Prices follow `path` (daily returns after START); before that a steady climb. Implied volatility is `iv`, spreads are `half` wide each side. `late` = how the ETF has moved since the option quotes were made."""
    late = 1.

    def __init__(self, path=(), iv=.18, half=.02, vix=16.):
        days, d = [], START
        while len(days) < 300: days.append(d); d = clock.add_sessions(d, -1)
        self.days = days[::-1]; self.px = [500.]
        for x in .0008 + .008 * (-1.) ** np.arange(299): self.px.append(self.px[-1] * (1 + x))
        d = START
        for x in path: d = clock.add_sessions(d, 1); self.days.append(d); self.px.append(self.px[-1] * (1 + x))
        self.iv, self.half, self.vix = iv, half, vix; self.listed = [START + timedelta(n) for n in range(1, 130) if (START + timedelta(n)).weekday() == 4]; self.now = datetime(START.year, START.month, START.day, 15, 46, tzinfo=clock.ET); self.fail = None; self.asked = 0; self.off = set(); self.chained = []       # off: ETFs whose quotes are switched off; chained: every ETF whose options were asked for

    def go(self, d: date, hour=15, minute=46): self.now = datetime(d.year, d.month, d.day, hour, minute, tzinfo=clock.ET); return self
    def spot(self, d): return self.px[self.days.index(d)]
    def history(self, path, done): return self.table(done)

    def table(self, day):
        n = self.days.index(day) + 1; i = pd.DatetimeIndex(self.days[:n]); f = lambda s, c: pd.DataFrame({"sym": s, "date": i, "open": c, "high": c, "low": c, "close": c}); p = np.array(self.px[:n]); return pd.concat([f("SPY", p), f("QQQ", p), f("TLT", p), f("SPX", 10 * p), f("NDX", 40 * p), f("VIX", self.vix), f("RATE", 4.)], ignore_index=True)

    def latest(self, session, since):
        self.asked += 1
        if self.fail: raise self.fail
        return Prices(self.table(session), session, self.now, [])

    def quote(self, d, e, k, cp, late=1.):
        S = self.spot(d) / late; T = max((e - d).days, .3) / 365; m = price_one(S, k, T, .04, 0., self.iv * (1 - .12 * np.log(k / S) / (self.iv * np.sqrt(T))), cp); m = max(m, cp * (S - k), .005); return max(round(m - self.half, 2), 0.), round(m + self.half, 2)      # American options never trade below intrinsic value

    def chain(self, sym, session, choose) -> Chain:
        S = self.spot(session); self.chained.append(sym); rows = []; listed = [e for e in self.listed if e >= session]
        for e in sorted(set(choose(listed))):
            w = max(4 * self.iv * np.sqrt((e - session).days / 365), .08)
            for k in np.arange(np.floor(S * (1 - w)), S * (1 + w) + 1):
                for cp in (1, -1): b, a = self.quote(session, e, k, cp, self.late); rows.append((e, (e - session).days, float(k), cp, b, a, occ_symbol(sym, e, cp, k)))
        return Chain(sym, session, S, self.now, clean(pd.DataFrame(rows, columns=["expiry", "days", "k", "cp", "bid", "ask", "symbol"])), listed, live=sym not in self.off)


class Scores:
    """A filter that says what it is told: one score per ETF, or {date: {ETF: score}}; `flow` is what the mixed funds have to do."""

    def __init__(self, say, flow=None): self.say, self.flow, self.raw, self.years, self.newest = say, flow, None, {2026: None}, START
    def load(self, source, session, done): self.raw = True
    def see(self, prices): return Told(prices, self.say.get(prices.session, self.say.get("then")) if any(isinstance(k, date) for k in self.say) else self.say, self.flow)


class Told:
    around = None
    def __init__(self, prices, say, flow=None): self.session, self.asof, self.p, self.say, self.flow = prices.session, prices.asof, prices, say, flow
    def score(self, s): return self.say[s]
    def closes(self, s): return self.p.table[self.p.table.sym == s].set_index("date").close
    def view(self, s): return {"sym": s, "score": self.say[s]}
    def past(self, s, n=260): return [{"d": "2026-06-01", "close": 1., "score": self.say[s], "calls": self.say[s] >= .5}]
    def forecast(self, sym, spot, trade): return {"p_target": .5, "p_stop": .4, "p_time": .1, "p_win": .5, "expected": .1, "held": 3., "days": 1000, "since": "1996-01-02", "spot": spot, "now": trade.now, "target": trade.target, "stop": trade.stop, "fan": [], "paths": [], "grid": {}}


def parse(symbol): r, t = symbol[:-15], symbol[-15:]; return r, date(2000 + int(t[:2]), int(t[2:4]), int(t[4:6])), 1 if t[6] == "C" else -1, int(t[7:]) / 1000


class FakeAlpaca:
    """Fills an order when its limit reaches `fill_at` of the way from the middle to the worst price; `portion` of the quantity at a time.
    `off` = the real prices are that much worse than the quoted ones. `cut` = the connection breaks right after this order arrived."""

    def __init__(self, market: Market, fill_at=0., portion=1., level=3, reject=None, equity=100_000., off=0., cut=0): self.m, self.fill_at, self.portion, self.level, self.reject, self.eq, self.off, self.cut = market, fill_at, portion, level, reject, equity, off, cut; self.orders, self.pos, self.sent, self.n, self.down = {}, {}, [], 0, False

    def _up(self):
        from optedge.live.broker import Unreachable
        if self.down: raise Unreachable("Could not reach Alpaca (Test).")

    def account(self): self._up(); return {"number": "•••1234", "equity": self.eq, "cash": self.eq, "options_power": self.eq, "level": self.level, "blocked": False, "status": "ACTIVE"}
    def price(self, sym, when=None): self._up(); return self.m.spot(self.m.now.date()) / (self.m.late if when else 1.)
    def quotes(self, symbols): self._up(); return {s: self.m.quote(self.m.now.date(), parse(s)[1], parse(s)[3], parse(s)[2]) for s in symbols}
    deals = {}                                        # what was paid for things that were closed directly at Alpaca
    def paid(self, symbol, side, n, since): return self.deals.get((symbol, side))
    def positions(self): self._up(); return {s: q for s, q in self.pos.items() if q}
    def order(self, oid): self._up(); return dict(self.orders[oid])
    def find(self, client_id): self._up(); return next((self.order(x["id"]) for x in self.sent if x["client_id"] == client_id), None)

    def submit(self, legs, contracts, net_debit, closing, client_id):
        from optedge.live.broker import BrokerError
        self._up()
        if self.reject: raise BrokerError(self.reject)
        assert not any(o["status"] == "new" for o in self.orders.values()), "two orders alive at once"
        assert client_id not in {x["client_id"] for x in self.sent}, "client id used twice"
        q = self.quotes([g["symbol"] for g in legs]); sign = -1 if closing else 1; mid = worst = size = 0.
        for g in legs: b, a = q[g["symbol"]]; s = sign * g["side"] * g["qty"]; mid += s * (a + b) / 2; worst += s * (a if s > 0 else b); size += g["qty"] * (a + b) / 2
        for g in legs: assert not closing or g["side"] * self.pos.get(g["symbol"], 0) >= contracts * g["qty"], "position intent mismatch"
        self.n += 1; oid = f"o{self.n}"; need = mid + self.fill_at * (worst - mid) + self.off * size; k = int(np.ceil(self.portion * contracts)) if net_debit >= round(need, 2) - 1e-9 else 0; self.sent.append({"client_id": client_id, "n": contracts, "limit": net_debit, "closing": closing, "id": oid, "legs": legs}); self.orders[oid] = {"id": oid, "status": "new", "filled": 0, "price": None}
        if self.cut == self.n: self.down = True; self._up()
        if k: self.fill(oid, k, round(need, 2) if self.off else net_debit)
        return oid

    def fill(self, oid, k, price):
        o = next(x for x in self.sent if x["id"] == oid)
        for g in o["legs"]: self.pos[g["symbol"]] = self.pos.get(g["symbol"], 0) + (-1 if o["closing"] else 1) * g["side"] * g["qty"] * k
        self.orders[oid] = {"id": oid, "status": "filled" if k == o["n"] else "new", "filled": k, "price": price}

    def cancel(self, oid):
        self._up()
        if self.orders[oid]["status"] == "new": self.orders[oid]["status"] = "canceled"
