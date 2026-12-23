"""One object behind both the dashboard and the command line: gets quotes, makes the plan, records and sends trades."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

from .. import config
from ..strategy import SYMS
from . import clock, quotes, signals
from .broker import AlpacaPaper, BrokerError, load_keys, save_keys, work
from .engine import Engine
from .journal import Journal, now as stamp
from .quotes import QuoteError

RISK_MIN, RISK_MAX = .005, .10


class ActionError(RuntimeError):
    """A request that cannot be carried out. The message is shown to the user as is."""


class Service:
    def __init__(self, root: Path = config.ROOT, source=quotes, make_broker=AlpacaPaper, now=lambda: datetime.now(clock.ET), waits=(45, 45, 60)):
        self.j = Journal(Path(root) / "state" / "optedge.db"); self.keyfile = Path(root) / "secrets" / "alpaca.json"; self.source, self.make_broker, self.now, self.waits = source, make_broker, now, waits
        self.lock = threading.RLock(); self.sending = threading.Lock(); self._data = None; self._engine = None; self._auto_retry = 0.0

    # ------------------------------------------------------------ pieces

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = Engine()
        return self._engine

    @property
    def account(self) -> str:
        return self.j.get("account")

    def broker(self):
        k = load_keys(self.keyfile)
        if not k:
            raise BrokerError("No Alpaca paper account is connected.")
        return self.make_broker(*k)

    def status(self) -> dict:
        return clock.status(self.now())

    # ------------------------------------------------------------ data and plan

    def data(self, force: bool = False):
        """(daily, chains), cached for a minute while the market is open and for ten minutes when it is closed."""
        st = self.status(); held = {(t["sym"], date.fromisoformat(g["expiry"])) for t in self.j.trades(self.account, "open", "closing") for g in t["legs"]}; key = (st["session"], st["phase"] == "closed", frozenset(held))
        with self.lock:
            if self._data and not force and self._data[0] == key and time.monotonic() - self._data[1] < (600 if st["phase"] == "closed" else 60):
                return self._data[2]
            with ThreadPoolExecutor(3) as ex:
                d = ex.submit(self.source.daily, st["session"]); c = {s: ex.submit(self.source.yahoo_chain, s, st["session"], {e for y, e in held if y == s}) for s in SYMS}; daily = d.result(); chains = {}
                for s, f in c.items():
                    try:
                        chains[s] = f.result()
                    except QuoteError as e:
                        daily.warnings.append(f"{s} options: {e}")
            self._data = (key, time.monotonic(), (daily, chains)); return daily, chains

    def equity(self, chains) -> float:
        """Built-in account: starting balance plus every closed and open result. Alpaca: what Alpaca says."""
        if self.account == "alpaca":
            return self.broker().account()["equity"]
        total = float(self.j.get("start"))
        for t in self.j.trades("builtin", "open", "closed"):
            if t["status"] == "closed":
                total += t["pnl"]
            elif t["sym"] in chains and (v := signals.mark(t, chains[t["sym"]])):
                total += 100 * t["contracts"] * (t["entry"] + v["sell"])
        return total

    def plan(self, force: bool = False) -> dict:
        with self.lock:                              # numba's parallel code aborts the process if two threads enter it together
            return self._plan(force)

    def _plan(self, force: bool) -> dict:
        st = self.status(); daily, chains = self.data(force)
        if self.account == "alpaca":
            self._reconcile(chains)
        eq = self.equity(chains); live = self.j.trades(self.account, "open", "closing"); busy = self.j.trades(self.account, "opening"); peak = max([eq, *(e["v"] for e in self.j.equity(self.account))] + ([float(self.j.get("start"))] if self.account == "builtin" else [])); braking = bool(self.j.get("brake")) and eq < (1 - signals.BRAKE_AT) * peak; p = signals.plan(daily, chains, self.engine, live + busy, eq, float(self.j.get("risk")), st["phase"] == "closed", signals.BRAKE_SIZE if braking else 1.0)
        p["exits"] = [e for e in p["exits"] if e["trade"]["status"] != "opening"]
        for e in p["entries"]:
            if any(t["sym"] == e["sym"] for t in busy):
                e |= {"action": "SENDING", "reason": "The order is being worked at Alpaca right now."}; e.pop("ticket", None)
        p |= {"phase": st["phase"], "next_decision": st["next_decision"].isoformat(), "early_close": st["early_close"], "account": self.account, "auto": bool(self.j.get("auto")), "peak": peak, "braking": braking}
        if braking: p["warnings"].append(f"Crash brake: the account is {1 - eq / peak:.0%} below its best value, so new trades are half their usual size.")
        if st["phase"] in ("decide", "closed"):
            self.j.save_equity(self.account, p["session"], round(eq, 2))
            for e in p["entries"]:
                self.j.save_signal(p["session"], e["sym"], e["state"], e["action"], {k: e["ticket"][k] for k in ("id", "mid", "worst", "maxloss", "entry", "contracts", "p_profit", "expected")} if "ticket" in e else {})
        return p

    def history(self) -> dict:
        daily, _ = self.data(); return {s: signals.history(daily, s) for s in SYMS}

    # ------------------------------------------------------------ opening and closing trades

    def _ticket(self, ticket_id: str) -> dict:
        for e in self.plan()["entries"]:
            if e.get("ticket", {}).get("id") == ticket_id:
                return e["ticket"]
        raise ActionError("Prices moved and this trade changed. Look at the updated card and try again.")

    def _record(self, k: dict, contracts: int, net: float, status: str) -> int:
        st = self.status(); c = signals.costs(k["legs"], net); m = {x: k[x] for x in ("name", "legs", "size", "expiry", "p_profit", "expected", "curve", "mid", "worst", "sd63")}; close0 = self._data[2][0].close[k["sym"]].iloc[-1]
        return self.j.add_trade(account=self.account, sym=k["sym"], state=k["state"], struct=k["struct"], status=status, opened=st["session"].isoformat(), contracts=contracts, entry=c["entry"], maxloss=c["maxloss"], net=net, maxgain=c["maxgain"], spot0=float(close0), vix0=k["vix"], **m)

    def enter(self, ticket_id: str, contracts: int | None = None, price: float | None = None, wait: bool = False) -> int:
        """Open the suggested trade. `price` is the net debit you actually got (built-in account only); default = worst quoted price."""
        with self.lock:
            k = self._ticket(ticket_id); n = int(contracts or k["contracts"])
            if not 1 <= n <= 10_000:
                raise ActionError("The number of contracts must be at least 1.")
            if self.account == "builtin":
                net = k["worst"] if price is None else float(price)
                if abs(net - k["mid"]) > max(.5 * abs(k["maxloss"]), .5):
                    raise ActionError(f"That is far from the current market: you entered {signals.price_text(net)} per share, and the market says {signals.price_text(k['mid'])}. Check the price and whether you paid or received it.")
                tid = self._record(k, n, net, "open"); self.j.note(f"Opened {n} × {k['sym']} {k['name'].lower()} ({signals.price_text(net)} per share)."); return tid
            self._need_open_market(); b = self.broker(); a = b.account()
            if a["blocked"]: raise ActionError("Alpaca has blocked trading on this account.")
            if a["level"] < 3: raise ActionError(f"This paper account has options level {a['level']}. These trades need level 3 (spreads); change it on alpaca.markets under account settings.")
            tid = self._record(k, n, k["mid"], "opening")
        return self._run(self._send_open, tid, wait)

    def exit(self, tid: int, price: float | None = None, wait: bool = False, reason: str | None = None) -> int:
        """Close a trade. `price` is the net amount per share you received (negative if you had to pay)."""
        with self.lock:
            t = self.j.trade(tid)
            if not t or t["status"] != "open" or t["account"] != self.account:
                raise ActionError("This trade is not open.")
            if self.account == "builtin":
                _, chains = self.data()
                if price is None:
                    v = signals.mark(t, chains[t["sym"]]) if t["sym"] in chains else None
                    if v is None: raise ActionError("There is no quote for one of the legs right now. Type the price you got instead.")
                    value = v["sell"]
                else:
                    value = float(price) - signals.FEE * sum(g["qty"] for g in t["legs"])
                self._close(t, value, reason or "Closed by you"); return tid
            self._need_open_market(); self.j.update_trade(tid, status="closing", reason=reason or "Closed by you")
        return self._run(self._send_close, tid, wait)

    def void(self, tid: int) -> None:
        """Remove a trade that was logged by mistake (kept in the file, no longer counted)."""
        t = self.j.trade(tid)
        if not t or t["account"] != "builtin" or t["status"] != "open": raise ActionError("Only open trades in the built-in account can be removed.")
        self.j.update_trade(tid, status="void", reason="Removed by you"); self.j.note(f"Removed trade #{tid} from the log.")

    def _need_open_market(self):
        if self.status()["phase"] == "closed": raise ActionError("The market is closed, so Alpaca cannot fill this now. Come back at about 3:45 pm New York time.")

    def _close(self, t: dict, value: float, reason: str) -> None:
        pnl = round(100 * t["contracts"] * (t["entry"] + value), 2); st = self.status(); self.j.update_trade(t["id"], status="closed", closed=st["session"].isoformat(), closed_at=stamp(), exit=value, pnl=pnl, reason=reason); self.j.note(f"Closed {t['contracts']} × {t['sym']} {t['name'].lower()}: {'+' if pnl >= 0 else '−'}${abs(pnl):,.0f}. {reason}.")

    # ------------------------------------------------------------ Alpaca orders (run in the background, one at a time)

    def _run(self, fn, tid: int, wait: bool) -> int:
        if wait: fn(tid)
        else: threading.Thread(target=fn, args=(tid,), daemon=True).start()
        return tid

    def _send_open(self, tid: int) -> None:
        t = self.j.trade(tid)
        with self.sending:
            try:
                f = work(self.broker(), t["legs"], t["contracts"], False, f"oe{tid}o{int(time.time())}", self.waits, on_order=lambda oid: self.j.update_trade(tid, order=oid))
            except Exception as e:
                self.j.update_trade(tid, status="void", reason=str(e)); self.j.note(f"{t['sym']} order failed: {e}", "error"); return
        if f is None:
            self.j.update_trade(tid, status="void", reason="Not filled"); self.j.note(f"{t['sym']} order was not filled, even at the worst quoted price. No trade.", "warning"); return
        c = signals.costs(t["legs"], f.net_debit); self.j.update_trade(tid, status="open", contracts=f.contracts, entry=c["entry"], maxloss=c["maxloss"], maxgain=c["maxgain"], net=f.net_debit); self.j.note(f"Alpaca filled {f.contracts} × {t['sym']} {t['name'].lower()} ({signals.price_text(f.net_debit)} per share).")

    def _send_close(self, tid: int) -> None:
        t = self.j.trade(tid); why = t["reason"]
        with self.sending:
            try:
                f = work(self.broker(), t["legs"], t["contracts"], True, f"oe{tid}c{int(time.time())}", self.waits, on_order=lambda oid: self.j.update_trade(tid, order=oid))
            except Exception as e:
                self.j.update_trade(tid, status="open", reason=None); self.j.note(f"Could not close {t['sym']} trade #{tid}: {e}", "error"); return
        if f is None:
            self.j.update_trade(tid, status="open", reason=None); self.j.note(f"The order to close {t['sym']} trade #{tid} was not filled. Try again, or close it on alpaca.markets.", "error"); return
        value = -f.net_debit - signals.FEE * sum(g["qty"] for g in t["legs"])
        if f.contracts < t["contracts"]:            # part of the trade is still open: book the closed part, keep the rest
            rest = t["contracts"] - f.contracts; keep = {k: v for k, v in t.items() if k not in ("id", "status", "contracts", "order", "reason")}
            self.j.add_trade(**keep, status="open", contracts=rest); self.j.update_trade(tid, contracts=f.contracts); t["contracts"] = f.contracts; self.j.note(f"Only {f.contracts} of the {t['sym']} contracts were closed; {rest} still open.", "warning")
        self._close(t, value, why)

    def _reconcile(self, chains) -> None:
        """Notice trades that were closed directly at Alpaca, and orders that were cut off by a restart."""
        if self.sending.locked(): return
        b = self.broker()
        for t in self.j.trades("alpaca", "opening", "closing"):
            if (datetime.fromisoformat(stamp()) - datetime.fromisoformat(t["opened_at"])).total_seconds() < 30 and t["status"] == "opening": continue
            if t.get("order"): b.cancel(t["order"])
            o = b.order(t["order"]) if t.get("order") else {"filled": 0}
            if t["status"] == "opening":
                if o["filled"]: c = signals.costs(t["legs"], o["price"]); self.j.update_trade(t["id"], status="open", contracts=o["filled"], entry=c["entry"], maxloss=c["maxloss"], net=o["price"])
                else: self.j.update_trade(t["id"], status="void", reason="Interrupted before it was filled")
            elif o["filled"] >= t["contracts"]: self._close(t, -o["price"] - signals.FEE * sum(g["qty"] for g in t["legs"]), t["reason"] or "Closed")
            else: self.j.update_trade(t["id"], status="open", reason=None)
        live = self.j.trades("alpaca", "open")
        if not live: return
        have = {p["symbol"] for p in b._call("GET", "https://paper-api.alpaca.markets/v2/positions") or []}; shared = [g["symbol"] for t in live for g in t["legs"]]
        for t in live:
            s = [g["symbol"] for g in t["legs"]]
            if not have & set(s) and all(shared.count(x) == 1 for x in s):
                v = signals.mark(t, chains[t["sym"]]) if t["sym"] in chains else None; self._close(t, v["sell"] if v else -t["entry"], "Closed outside this app" + ("" if v else ", result unknown"))

    # ------------------------------------------------------------ automation

    def auto_tick(self) -> bool:
        """Called every 20 seconds by the dashboard process. Trades once per session, 15 minutes before the close.
        The built-in account can also catch up after the close, on closing quotes, which is how the backtest traded."""
        if not self.j.get("auto") or time.monotonic() < self._auto_retry: return False
        st = self.status(); s = st["session"].isoformat()
        if self.j.get("auto_done") == s: return False
        on_time = st["phase"] == "decide" and st["now"] >= st["next_decision"]; late = st["phase"] == "closed" and self.account == "builtin" and st["now"].date() == st["session"] 
        if not (on_time or late): return False
        try:
            self.auto_run(); self.j.set("auto_done", s); return True
        except (QuoteError, BrokerError, ActionError) as e:
            self._auto_retry = time.monotonic() + 60; self.j.note(f"Automatic trading will retry in a minute: {e}", "warning"); return False

    def auto_run(self) -> None:
        p = self.plan(force=True); n = 0
        for e in p["exits"]:
            if e["action"] == "EXIT" and e["trade"]["status"] == "open": self.exit(e["trade"]["id"], wait=True, reason=e["reason"].rstrip(".")); n += 1
        for sym in SYMS:                             # plan again after every trade: slots, risk and equity have changed
            e = next(x for x in self.plan()["entries"] if x["sym"] == sym)
            if e["action"] == "ENTER": self.enter(e["ticket"]["id"], wait=True); n += 1
        if not n: self.j.note(f"Automatic check for {p['session']}: nothing to do.")

    # ------------------------------------------------------------ settings

    def settings(self) -> dict:
        return {"account": self.account, "risk": float(self.j.get("risk")), "start": float(self.j.get("start")), "auto": bool(self.j.get("auto")), "brake": bool(self.j.get("brake")), "alpaca": load_keys(self.keyfile) is not None}

    def update(self, risk: float | None = None, auto: bool | None = None, account: str | None = None, start: float | None = None, brake: bool | None = None) -> dict:
        if risk is not None:
            if not RISK_MIN <= risk <= RISK_MAX: raise ActionError(f"Risk per trade must be between {RISK_MIN:.1%} and {RISK_MAX:.0%}.")
            self.j.set("risk", round(float(risk), 4))
        if account is not None:
            if account not in ("builtin", "alpaca") or (account == "alpaca" and not load_keys(self.keyfile)): raise ActionError("Connect an Alpaca paper account first.")
            if account != self.account: self.j.set("account", account); self.j.set("auto_done", None)
        if start is not None:
            if not 1_000 <= start <= 1e9: raise ActionError("The starting balance must be at least $1,000.")
            if self.j.trades("builtin", "open", "closed"): raise ActionError("The built-in account already has trades. Reset it to change the starting balance.")
            self.j.set("start", float(start))
        if brake is not None: self.j.set("brake", bool(brake)); self.j.note(f"Crash brake turned {'on' if brake else 'off'}.")
        if auto is not None: self.j.set("auto", bool(auto)); self.j.note(f"Automatic trading turned {'on' if auto else 'off'}.")
        return self.settings()

    def reset_builtin(self, start: float) -> dict:
        """Start over. Old trades are kept in the file under an archive name."""
        if not 1_000 <= start <= 1e9: raise ActionError("The starting balance must be at least $1,000.")
        tag = f"builtin-{datetime.now():%Y%m%d%H%M%S}"
        with self.j._db() as db:
            for t in ("trades", "equity"): db.execute(f"update {t} set account = ? where account = 'builtin'", (tag,))
        self.j.set("start", float(start)); self.j.set("auto_done", None); self.j.note(f"Built-in account restarted with ${start:,.0f}."); return self.settings()

    def connect(self, key: str, secret: str) -> dict:
        key, secret = key.strip(), secret.strip()
        if not key or not secret: raise ActionError("Enter both the key and the secret.")
        a = self.make_broker(key, secret).account(); save_keys(self.keyfile, key, secret); self.j.set("account", "alpaca"); self.j.set("auto_done", None); self.j.note(f"Connected Alpaca paper account {a['number']}."); return a

    def disconnect(self) -> dict:
        self.keyfile.unlink(missing_ok=True); self.j.set("account", "builtin"); self.j.note("Disconnected Alpaca and deleted the saved keys."); return self.settings()
