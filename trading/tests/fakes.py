"""A small made-up market and a make-believe Alpaca, so the live system can be tested without a network."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from optedge.live import clock
from optedge.live.quotes import ChainSnapshot, Daily, clean, occ_symbol, pick_expiries
from optedge.pricing.black_scholes import price_one

EXPIRY_DAYS = (2, 8, 17, 31, 59)


class Market:
    """Prices follow `path` (daily returns after `start`); before that a steady climb. Implied volatility is `iv`, spreads are `half` wide each side."""

    def __init__(self, start=date(2026, 6, 1), path=(), vix=(), vix3m=20.0, iv=.18, half=.03, up=True):
        days, d = [], start
        while len(days) < 300: days.append(d); d = clock.add_sessions(d, -1)
        self.days = days[::-1]; r = (.0008 if up else -.0012) + .008 * (-1.0) ** np.arange(299); self.px = [500.0]
        for x in r: self.px.append(self.px[-1] * (1 + x))
        self.v = [16.0] * 300; self.start = start; d = start
        for x, v in zip(path, vix or [16.0] * len(path)): d = clock.add_sessions(d, 1); self.days.append(d); self.px.append(self.px[-1] * (1 + x)); self.v.append(v)
        self.vix3m, self.iv, self.half, self.expiries = vix3m, iv, half, [start + timedelta(n) for n in range(1, 130) if (start + timedelta(n)).weekday() == 4]; self.now = datetime(start.year, start.month, start.day, 15, 46, tzinfo=clock.ET); self.fail = None

    def go(self, d: date, hour=15, minute=46): self.now = datetime(d.year, d.month, d.day, hour, minute, tzinfo=clock.ET); return self

    def spot(self, d): return self.px[self.days.index(d)]

    def daily(self, session) -> Daily:
        if self.fail: raise self.fail
        n = self.days.index(session) + 1; i = pd.DatetimeIndex(self.days[:n]); return Daily(pd.DataFrame({"SPY": self.px[:n], "QQQ": self.px[:n], "VIX": self.v[:n], "VIX3M": self.vix3m}, index=i), .04, session, self.now, [])

    def quote(self, d, e, k, cp):
        T = (e - d).days / 365; m = price_one(self.spot(d), k, T, .04, 0., self.iv * (1 - .15 * np.log(k / self.spot(d)) / (self.iv * np.sqrt(T))), cp); m = max(m, cp * (self.spot(d) - k), .005);              # American options never trade below intrinsic value
        return max(round(m - self.half, 2), 0.), round(m + self.half, 2)

    def yahoo_chain(self, sym, session, also=frozenset()) -> ChainSnapshot:
        S = self.spot(session); rows = []
        for e in sorted(set(pick_expiries(self.expiries, session).values()) | set(also)):
            w = max(3 * self.iv * np.sqrt((e - session).days / 365), .25)
            for k in np.arange(np.floor(S * (1 - w) / 2) * 2, S * (1 + w) + 2, 2.0):
                for cp in (1, -1): b, a = self.quote(session, e, k, cp); rows.append((e, (e - session).days, float(k), cp, b, a, 10, 10, occ_symbol(sym, e, cp, k)))
        return ChainSnapshot(sym, session, S, self.now, clean(pd.DataFrame(rows, columns=["expiry", "dte", "k", "cp", "bid", "ask", "oi", "vol", "symbol"])))


def parse(symbol):
    r = symbol[:-15]; t = symbol[-15:]; return r, date(2000 + int(t[:2]), int(t[2:4]), int(t[4:6])), 1 if t[6] == "C" else -1, int(t[7:]) / 1000


class FakeAlpaca:
    """Fills an order when its limit reaches `fill_at` of the way from the middle to the worst price; `portion` of the quantity at a time."""

    def __init__(self, market: Market, fill_at=0.0, portion=1.0, level=3, reject=None, equity=100_000.0):
        self.m, self.fill_at, self.portion, self.level, self.reject, self.eq = market, fill_at, portion, level, reject, equity; self.orders, self.pos, self.sent, self.n = {}, {}, [], 0

    def account(self): return {"number": "•••1234", "equity": self.eq, "cash": self.eq, "options_power": self.eq, "level": self.level, "blocked": False, "status": "ACTIVE"}

    def quotes(self, symbols): return {s: self.m.quote(self.m.now.date(), *parse(s)[1:2], parse(s)[3], parse(s)[2]) for s in symbols}

    def submit(self, legs, contracts, net_debit, closing, client_id):
        from optedge.live.broker import BrokerError
        if self.reject: raise BrokerError(self.reject)
        assert not any(o["status"] == "new" for o in self.orders.values()), "two orders alive at once"
        assert client_id not in {x["client_id"] for x in self.sent}, "client id used twice"
        q = self.quotes([g["symbol"] for g in legs]); sign = -1 if closing else 1; mid = worst = 0.
        for g in legs: b, a = q[g["symbol"]]; s = sign * g["side"] * g["qty"]; mid += s * (a + b) / 2; worst += s * (a if s > 0 else b)
        self.n += 1; oid = f"o{self.n}"; need = mid + self.fill_at * (worst - mid); hit = net_debit >= round(need, 2) - 1e-9; k = int(np.ceil(self.portion * contracts)) if hit else 0
        for g in legs: self.pos[g["symbol"]] = self.pos.get(g["symbol"], 0) + sign * g["side"] * g["qty"] * k
        self.orders[oid] = {"id": oid, "status": "filled" if k == contracts else "new", "filled": k, "price": net_debit if k else None}; self.sent.append({"client_id": client_id, "n": contracts, "limit": net_debit, "closing": closing, "id": oid}); return oid

    def order(self, oid): return dict(self.orders[oid])

    def cancel(self, oid):
        if self.orders[oid]["status"] == "new": self.orders[oid]["status"] = "canceled"

    def _call(self, method, url, **kw): return [{"symbol": s} for s, q in self.pos.items() if q]
