"""Alpaca PAPER trading. Real-money trading is deliberately impossible here: the only trading address in
this file is the paper one, and live-account keys are refused by it.

The keys are stored in secrets/alpaca.json, readable only by this user account and ignored by git.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .desk import floor

PAPER = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"
DONE = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}


class BrokerError(RuntimeError):
    """Shown to the user as is."""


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

class AlpacaPaper:
    def __init__(self, key: str, secret: str, http=None):
        self.http = http or requests.Session(); self.head = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def _call(self, method: str, url: str, **kw):
        try:
            r = self.http.request(method, url, headers=self.head, timeout=15, **kw)
        except requests.RequestException as e:
            raise BrokerError(f"Could not reach Alpaca ({type(e).__name__}).") from None
        if r.status_code in (401, 403) and "/orders" not in url:
            raise BrokerError("Alpaca refused these keys. Use the keys from the PAPER account page; live keys do not work here.")
        if r.status_code >= 400:
            try:
                msg = r.json().get("message", "")
            except ValueError:
                msg = ""
            raise BrokerError(f"Alpaca said no: {msg or r.status_code}")
        return r.json() if r.content else None

    def account(self) -> dict:
        a = self._call("GET", f"{PAPER}/v2/account"); level = int(a.get("options_trading_level") or a.get("options_approved_level") or 0)
        return {"number": "•••" + str(a.get("account_number") or "")[-4:], "equity": float(a["equity"]), "cash": float(a["cash"]), "options_power": float(a.get("options_buying_power") or a.get("buying_power") or 0), "level": level,
                "blocked": bool(a.get("trading_blocked") or a.get("account_blocked")), "status": a.get("status")}

    def quotes(self, symbols: list[str]) -> dict[str, tuple[float, float]]:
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

    @staticmethod
    def _net(o: dict) -> float | None:
        """Net debit per share actually paid, from the leg fills when they are given (the sign is then beyond doubt)."""
        legs = [g for g in o.get("legs") or [] if g.get("filled_avg_price") not in (None, "")]
        if legs and len(legs) == len(o["legs"]):
            return sum((1 if g["side"] == "buy" else -1) * float(g.get("ratio_qty") or 1) * float(g["filled_avg_price"]) for g in legs)
        if o.get("filled_avg_price") in (None, ""): return None
        return float(o["filled_avg_price"]) * (-1 if o.get("side") == "sell" and not legs else 1)      # selling a single option brings money in

    def held(self) -> set[str]: return {p["symbol"] for p in self._call("GET", f"{PAPER}/v2/positions") or []}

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


def work(broker, legs: list[dict], contracts: int, closing: bool, tag: str, waits=(45, 45, 60), poll: float = 2.0, on_order=lambda oid: None, sleep=time.sleep, clock=time.monotonic) -> Fill | None:
    """Ask for the middle price first, then move to the worst quoted price in steps. Returns what was filled, or None.

    Every step uses fresh quotes. Orders are cancelled and confirmed dead before the next one is sent, so
    the position can never be doubled.
    """
    left, paid, got = contracts, 0.0, 0
    for i, wait in enumerate(waits):
        q = broker.quotes([g["symbol"] for g in legs])
        if any(g["symbol"] not in q for g in legs):
            raise BrokerError("Alpaca has no quote for one of the legs.")
        sign = -1 if closing else 1; mid = worst = 0.0
        for g in legs:
            b, a = q[g["symbol"]]; s = sign * g["side"] * g["qty"]; mid += s * .5 * (a + b); worst += s * (a if s > 0 else b)
        frac = i / max(len(waits) - 1, 1); price = mid + frac * (worst - mid)
        if closing and i == len(waits) - 1:
            price = min(price + .02 + .1 * (worst - mid), -floor(legs)) if len(legs) > 1 else price + .02 + .1 * (worst - mid)      # an exit has to happen: go a little past the quotes, but never pay more than the width of the spread
        if len(legs) == 1: price = max(price, .01) if sign * legs[0]["side"] > 0 else min(price, -.01)      # one option always has a price above zero
        price = round(price, 2) if abs(price) >= .005 else .01     # a limit of exactly zero may be refused
        oid = broker.submit(legs, left, price, closing, f"{tag}-{i}"); on_order(oid); end = clock() + wait; o = broker.order(oid)
        while o["status"] not in DONE and clock() < end:
            sleep(poll); o = broker.order(oid)
        if o["status"] not in DONE:
            broker.cancel(oid); end = clock() + 20
            while (o := broker.order(oid))["status"] not in DONE:
                if clock() > end:
                    raise BrokerError("Alpaca did not confirm a cancelled order. Check the account on alpaca.markets before trading again.")
                sleep(min(poll, 1))
        if o["filled"]:
            paid += o["filled"] * (o["price"] if o["price"] is not None else price); got += o["filled"]; left -= o["filled"]
        if o["status"] == "rejected" and not o["filled"]:
            raise BrokerError("Alpaca rejected the order.")
        if left <= 0:
            break
    return Fill(got, paid / got) if got else None
