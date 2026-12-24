"""Alpaca PAPER trading. Real-money trading is deliberately impossible here: the only trading address in
this file is the paper one, and live-account keys are refused by it.

The keys are stored in secrets/alpaca.json, readable only by this user account and ignored by git.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .desk import SMALLEST, floor

PAPER = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"
DONE = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}


class BrokerError(RuntimeError):
    """Shown to the user as is. `code` is Alpaca's HTTP status, if it answered."""
    def __init__(self, text: str, code: int = 0): super().__init__(text); self.code = code


class Unreachable(BrokerError):
    """No answer, so whatever was asked for may have happened or not."""


# ---------------------------------------------------------------- keys

def save_keys(path: Path, key: str, secret: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"key": key, "secret": secret}, f)
    os.chmod(path, 0o600)


def load_keys(path: Path) -> tuple[str, str] | None:
    try:
        d = json.loads(path.read_text()); return d["key"], d["secret"]
    except (OSError, ValueError, KeyError):
        return None


# ---------------------------------------------------------------- client

def _utc(t: datetime) -> str: return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AlpacaPaper:
    def __init__(self, key: str, secret: str, http=None, sleep=time.sleep):
        self.http = http or requests.Session(); self.head = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}; self.sleep = sleep

    def _call(self, method: str, url: str, **kw):
        for rest in (1, 3, 0) if method == "GET" else (0,):      # when a computer has just woken up, the first question often gets no answer
            try:
                r = self.http.request(method, url, headers=self.head, timeout=15, **kw)
            except requests.RequestException as e:
                trouble = f"Could not reach Alpaca ({type(e).__name__})."
            else:
                if r.status_code < 500 and r.status_code != 429: break
                trouble = f"Alpaca did not answer properly ({r.status_code})."
            if not rest: raise Unreachable(trouble)
            self.sleep(rest)
        if r.status_code in (401, 403) and "/orders" not in url:
            raise BrokerError("Alpaca refused these keys. Use the keys from the PAPER account page; live keys do not work here.", r.status_code)
        if r.status_code >= 400:
            try:
                msg = r.json().get("message", "")
            except ValueError:
                msg = ""
            raise BrokerError(f"Alpaca said no: {msg or r.status_code}", r.status_code)
        return r.json() if r.content else None

    def account(self) -> dict:
        a = self._call("GET", f"{PAPER}/v2/account"); level = int(a.get("options_trading_level") or a.get("options_approved_level") or 0)
        return {"number": "•••" + str(a.get("account_number") or "")[-4:], "equity": float(a["equity"]), "cash": float(a["cash"]), "options_power": float(a.get("options_buying_power") or a.get("buying_power") or 0), "level": level,
                "blocked": bool(a.get("trading_blocked") or a.get("account_blocked")), "status": a.get("status")}

    def price(self, sym: str, when: datetime | None = None) -> float:
        """Price of an ETF now, or at an earlier moment of the day: the last trade on the exchange IEX, which is free and live."""
        if when is None: return float(self._call("GET", f"{DATA}/v2/stocks/{sym}/trades/latest", params={"feed": "iex"})["trade"]["p"])
        d = self._call("GET", f"{DATA}/v2/stocks/{sym}/trades", params={"feed": "iex", "start": _utc(when - timedelta(minutes=5)), "end": _utc(when), "sort": "desc", "limit": 1})["trades"]
        if not d: raise BrokerError(f"No {sym} trade was found around {when:%-I:%M %p}.")
        return float(d[0]["p"])

    def quotes(self, symbols: list[str]) -> dict[str, tuple[float, float]]:
        """Alpaca's free quotes. They are current, but each option is off by up to 8 cents at random, so they are only the second choice."""
        d = self._call("GET", f"{DATA}/v1beta1/options/snapshots", params={"symbols": ",".join(symbols), "feed": "indicative"}); out = {}
        for s, q in (d.get("snapshots") or {}).items():
            q = q.get("latestQuote") or {}
            if q.get("ap"):
                out[s] = (float(q.get("bp") or 0), float(q["ap"]))
        return out

    def submit(self, legs: list[dict], contracts: int, net_debit: float, closing: bool, client_id: str) -> str:
        """One order for the whole trade. net_debit > 0 pays, < 0 receives. A single leg goes out as an ordinary order (whose limit is always positive), several legs as one all-or-nothing order."""
        def leg(g):
            buy = (g["side"] > 0) != closing
            return {"symbol": g["symbol"], "ratio_qty": str(g["qty"]), "side": "buy" if buy else "sell", "position_intent": f"{'buy' if buy else 'sell'}_to_{'close' if closing else 'open'}"}
        if len(legs) == 1: g = leg(legs[0]); return self._call("POST", f"{PAPER}/v2/orders", json={"symbol": g["symbol"], "qty": str(contracts * legs[0]["qty"]), "side": g["side"], "type": "limit", "limit_price": f"{abs(net_debit):.2f}", "time_in_force": "day", "position_intent": g["position_intent"], "client_order_id": client_id})["id"]
        body = {"order_class": "mleg", "qty": str(contracts), "type": "limit", "limit_price": f"{net_debit:.2f}", "time_in_force": "day", "client_order_id": client_id, "legs": [leg(g) for g in legs]}
        return self._call("POST", f"{PAPER}/v2/orders", json=body)["id"]

    def order(self, oid: str) -> dict:
        o = self._call("GET", f"{PAPER}/v2/orders/{oid}", params={"nested": "true"})
        return {"id": o["id"], "status": o["status"], "filled": int(float(o.get("filled_qty") or 0)), "price": self._net(o)}

    def find(self, client_id: str) -> dict | None:
        """The order that was sent under this name, or None if it never arrived."""
        try: return self.order(self._call("GET", f"{PAPER}/v2/orders:by_client_order_id", params={"client_order_id": client_id})["id"])
        except BrokerError as e:
            if e.code == 404: return None
            raise

    @staticmethod
    def _net(o: dict) -> float | None:
        """Net debit per share actually paid, from the leg fills when they are given (the sign is then beyond doubt)."""
        legs = [g for g in o.get("legs") or [] if g.get("filled_avg_price") not in (None, "")]
        if legs and len(legs) == len(o["legs"]):
            return sum((1 if g["side"] == "buy" else -1) * float(g.get("ratio_qty") or 1) * float(g["filled_avg_price"]) for g in legs)
        if o.get("filled_avg_price") in (None, ""): return None
        return float(o["filled_avg_price"]) * (-1 if o.get("side") == "sell" and not legs else 1)      # selling a single option brings money in

    def positions(self) -> dict[str, int]:
        """Everything the account holds: contracts (or shares) per symbol, negative when sold."""
        return {p["symbol"]: int(float(p["qty"])) for p in self._call("GET", f"{PAPER}/v2/positions") or []}

    def paid(self, symbol: str, side: int, n: int, since: datetime) -> float | None:
        """Average price at which the last n contracts were bought (side 1) or sold (-1) in this account, no matter who did it. None = there were not that many."""
        left, total = n, 0.0
        for a in self._call("GET", f"{PAPER}/v2/account/activities", params={"activity_types": "FILL", "after": _utc(since), "direction": "desc", "page_size": 100}) or []:
            if a["symbol"] == symbol and (a["side"] == "buy") == (side > 0):
                k = min(left, int(float(a["qty"]))); total += k * float(a["price"]); left -= k
                if not left: return total / n
        return None

    def cancel(self, oid: str) -> None:
        try:
            self._call("DELETE", f"{PAPER}/v2/orders/{oid}")
        except BrokerError:
            pass                                   # already filled or gone; the caller reads the final status next


# ---------------------------------------------------------------- working an order

@dataclass
class Fill:
    contracts: int
    net_debit: float                                # average per share


def limit(legs: list[dict], q: dict[str, tuple[float, float]], closing: bool, step: int) -> float:
    """Net price per share to ask for: the middle (step 0), the worst quoted price (1), or a little more than that (2).

    An order whose limit reaches the real price is filled at the real price, so the last step decides whether there is a trade, not what it costs.
    It gives way further when a trade has to be closed than when one could be opened.
    """
    sign = -1 if closing else 1; mid = worst = size = 0.0
    for g in legs:
        b, a = q[g["symbol"]]; s = sign * g["side"] * g["qty"]; mid += s * .5 * (a + b); worst += s * (a if s > 0 else b); size += g["qty"] * .5 * (a + b)
    price = (mid, worst, worst + (.05 + .10 * size if closing else .02 + .05 * size))[step]
    if len(legs) == 1: price = max(price, .01) if sign * legs[0]["side"] > 0 else min(price, -.01)      # one option always has a price above zero
    elif closing: price = min(price, -floor(legs))             # never pay more than the width of the spread
    elif mid < 0: price = min(price, -SMALLEST)                # a trade that is meant to bring in money never costs any
    return round(price, 2) if abs(price) >= .005 else .01      # a limit of exactly zero may be refused


def _end(broker, oid: str, sleep, clock) -> dict:
    """Cancel an order and wait until it is confirmed dead."""
    broker.cancel(oid); end = clock() + 20
    while (o := broker.order(oid))["status"] not in DONE:
        if clock() > end: raise BrokerError("Alpaca did not confirm a cancelled order. Check the account on alpaca.markets before trading again.")
        sleep(1)
    return o


def work(broker, legs: list[dict], contracts: int, closing: bool, tag: str, quotes=None, waits=(10, 10, 45), poll: float = 1.0, on_order=lambda oid: None, still=lambda: True, sleep=time.sleep, clock=time.monotonic) -> Fill | None:
    """Ask for the middle price first, then for the worst quoted price, then for a little more. Returns what was filled, or None.

    Every step uses fresh quotes, from `quotes` if given. Orders are cancelled and confirmed dead before the next one is sent, so the position can never be doubled.
    `still` says whether the market is open. The orders are called tag-0, tag-1, …, so that `tally` can find them if this is cut off.
    """
    left, paid, got = contracts, 0.0, 0
    for i, wait in enumerate(waits):
        if not still(): break
        q = quotes() if quotes else broker.quotes([g["symbol"] for g in legs])
        if any(g["symbol"] not in q for g in legs):
            raise BrokerError("Alpaca has no quote for one of the legs.")
        price = limit(legs, q, closing, 2 if i == len(waits) - 1 else min(i, 1)); send = lambda: broker.submit(legs, left, price, closing, f"{tag}-{i}")
        try: oid = send()
        except Unreachable: o = broker.find(f"{tag}-{i}"); oid = o["id"] if o else send()      # did it arrive? A name can be used only once, so it cannot arrive twice
        on_order(oid); end = clock() + wait; o = broker.order(oid)
        while o["status"] not in DONE and clock() < end:
            sleep(poll); o = broker.order(oid)
        if o["status"] not in DONE: o = _end(broker, oid, sleep, clock)
        if o["filled"]:
            paid += o["filled"] * (o["price"] if o["price"] is not None else price); got += o["filled"]; left -= o["filled"]
        if o["status"] == "rejected" and not o["filled"]:
            raise BrokerError("Alpaca rejected the order.")
        if left <= 0:
            break
    return Fill(got, paid / got) if got else None


def tally(broker, tag: str, tries: int = 3, sleep=time.sleep, clock=time.monotonic) -> Fill | None:
    """What became of the orders of `work` when it was cut off: ends those that are still alive and adds up what was filled."""
    paid, got = 0.0, 0
    for i in range(tries):
        o = broker.find(f"{tag}-{i}")
        if o and o["status"] not in DONE: o = _end(broker, o["id"], sleep, clock)
        if o and o["filled"]: paid += o["filled"] * o["price"]; got += o["filled"]
    return Fill(got, paid / got) if got else None
