"""The system running by itself: looks at the market, decides once a day, trades, and tells the dashboard what it is doing.

The main account trades version 2. Next to it a second practice account trades the challenger, so that the two can be compared on days nobody has seen yet.
The challenger decides after the main account, and nothing that goes wrong there can hold up the main account.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..filter.brain import Brain
from ..filter.gate import KINDS, NAMES
from ..rules import BOND, CALLS, LEVELS, RACE as DAYS, RIVAL, SPREADS, SYMS, bond_calendar, bond_engine
from . import clock, desk, quotes
from .broker import AlpacaPaper, BrokerError, load_keys, save_keys, work
from .feed import Feed
from .journal import Journal, now as stamp
from .quotes import QuoteError

SECOND, RACE = "rival", "race"        # the challenger's account, and the main account as an index that starts at 1 together with it
LOCK = threading.RLock()              # one for the whole process: numba's parallel code aborts it if two threads enter together
KEEP = ("name", "legs", "units", "expiry", "days", "last_day", "sessions", "target", "stop", "mid", "worst", "spot", "limit")      # what a trade remembers of its ticket


class ActionError(RuntimeError):
    """A request that cannot be carried out. The message is shown to the user as is."""


class Service:
    def __init__(self, root: Path = config.HOME, source=quotes, make_broker=AlpacaPaper, now=lambda: datetime.now(clock.ET), waits=(45, 45, 60), brain=None):
        self.root = Path(root); self.j = Journal(self.root / "state" / "journal.db"); self.keyfile = self.root / "secrets" / "alpaca.json"; self.brain = brain or Brain(self.root / "state" / "history.parquet"); self.source, self.make_broker, self.now, self.waits = source, make_broker, now, waits; self.feed = Feed()
        self.lock = LOCK; self.sending = threading.Lock(); self._mind = self._chains = None; self._retry = 0.; self._looked = -1e9; self._hurry = 1.; self._told = None; self._warn: dict[str, str] = {}; self._stale: list[str] = []; self._rest = 0.; self._sore = None

    # ------------------------------------------------------------ pieces

    @property
    def account(self) -> str: return self.j.get("account")

    @property
    def level(self): return LEVELS[self.j.get("level")]

    def broker(self):
        k = load_keys(self.keyfile)
        if not k: raise BrokerError("No Alpaca paper account is connected.")
        return self.make_broker(*k)

    def status(self) -> dict: return clock.status(self.now())

    def rate(self) -> float: return float(np.log1p(self.mind().closes("RATE").iloc[-1] / 100))

    # ------------------------------------------------------------ data

    def mind(self, force: bool = False):
        """The filter's view of the newest prices, at most a minute old while the market is open."""
        st = self.status(); key = (st["session"], st["phase"] == "closed")
        with self.lock:
            if self._mind and not force and self._mind[0] == key and time.monotonic() - self._mind[1] < (900 if key[1] else 50): return self._mind[2]
            if self.brain.raw is None: self.feed.emit("stage", stage="history", text="Loading 40 years of prices")
            end = datetime.combine(st["session"], clock.close_time(st["session"]), clock.ET); self.brain.load(self.source, st["session"], st["session"] if st["now"] - end > timedelta(hours=1) else clock.add_sessions(st["session"], -1))
            if not self.brain.years: self.feed.emit("stage", stage="train", text="Training five models on every year since 1990")
            x = self.source.latest(st["session"], self.brain.newest); m = self.brain.see(x); have = {*m.closes("SPY").index[-30:].date}; lost = [d for i in range(21, 0, -1) if (d := clock.add_sessions(st["session"], -i)) not in have]; self._stale = x.warnings + [f"Yahoo has lost the prices of {d:%A %b %-d}, so the filter takes two days for one." for d in lost]; self._mind = (key, time.monotonic(), m); return m

    def warnings(self, bonds: bool = False) -> list[str]: return [w for w in self._stale if bonds or "challenger" not in w] + [w for s, w in self._warn.items() if bonds or s != BOND]

    def _held(self) -> dict[str, set[date]]:
        out = {s: set() for s in SYMS}
        for t in self.j.trades(self.account, "open", "closing") + self.j.trades(SECOND, "open"): out.setdefault(t["sym"], set()).add(date.fromisoformat(t["expiry"]))
        return out

    def chains(self, force: bool = False) -> dict:
        """Option quotes for the contracts that could be traded and those that are held."""
        st = self.status(); held = self._held(); extra = bond_engine(st["session"]); syms = [*SYMS] + [BOND] * (extra is not None or BOND in held); held.setdefault(BOND, set()); key = (st["session"], st["phase"] == "closed", tuple(sorted((s, *map(str, sorted(e))) for s, e in held.items())))
        with self.lock:
            if self._chains and not force and self._chains[0] == key and time.monotonic() - self._chains[1] < (1800 if key[1] else 170 if all(c.live for s, c in self._chains[2].items() if s in SYMS) else 45): return self._chains[2]
            self.feed.emit("stage", stage="quotes", text="Reading option quotes"); choose = lambda s: lambda listed: [e for g in ((CALLS, SPREADS) if s != BOND else (extra,) if extra else ()) if (e := desk.pick_expiry(listed, st["session"], g))] + [e for e in held[s] if e in listed]; out, self._warn = {}, {}
            with ThreadPoolExecutor(3) as ex:
                got = {s: ex.submit(self.source.chain, s, st["session"], choose(s)) for s in syms}
                for s, f in got.items():
                    file = self.root / "state" / f"quotes_{s}.parquet"; c = None
                    try: c = f.result()
                    except QuoteError as e: self._warn[s] = f"{s} options: {e}"
                    if c and c.live: quotes.keep(c, file)
                    elif key[1] and (old := quotes.kept(s, st["session"], file, held[s])): c = old       # after hours the closing quotes are the right ones
                    if c: out[s] = c
            self._chains = (key, time.monotonic(), out); return out

    def equity(self, chains, account: str | None = None) -> float:
        """Practice accounts: starting balance plus every closed and open result. Alpaca: what Alpaca says."""
        account = account or self.account
        if account == "alpaca": return self.broker().account()["equity"]
        total = float(self.j.get("rival_start" if account == SECOND else "start"))
        for t in self.j.trades(account, "open", "closed"):
            if t["status"] == "closed": total += t["pnl"]; continue
            v = desk.mark(t, chains[t["sym"]], self.rate()) if t["sym"] in chains else None; total += 100 * t["contracts"] * (t["entry"] + v["sell"]) if v else (t.get("trail") or [[0, 0, 0.]])[-1][2]
        return total

    # ------------------------------------------------------------ the plan

    def plan(self, force: bool = False) -> dict:
        with self.lock: return self._plan(force)

    def _plan(self, force: bool) -> dict:
        st = self.status(); m = self.mind(force); self._settle(m, st); C = self.chains(force); r = self.rate()
        if self.account == "alpaca": self._reconcile(C, r)
        eq = self.equity(C); p = desk.plan(m, C, self.j.trades(self.account, "open", "closing"), eq, self.level, r, self.warnings(), int(self.j.get("min_hold")), self.j.trades(self.account, "opening")); self._follow(p, C, m, r); self._race(eq, p["session"], st["phase"] in ("decide", "closed"))
        past = [e["v"] for e in self.j.equity(self.account)]; p |= {"phase": st["phase"], "next_decision": st["next_decision"].isoformat(), "early_close": st["early_close"], "account": self.account, "auto": bool(self.j.get("auto")), "decided": self.j.get("auto_done"), "peak": max([eq, *past] + ([float(self.j.get("start"))] if self.account == "builtin" else []))}
        if st["phase"] in ("decide", "closed"):
            self.j.save_equity(self.account, p["session"], round(eq, 2))
            for e in p["entries"]:
                if e["action"] not in ("DONE", "SENDING"): k = e.get("ticket"); self.j.save_signal(p["session"], e["sym"], e["engine"], e["score"], e["action"], {"id": k["id"], "contracts": k["contracts"], "worst": k["worst"]} if k else {})
        return p

    def _follow(self, p: dict, C: dict, m, r: float) -> None:
        """Write today's result of every open trade into its trail, and work out its odds from here on."""
        for x in p["exits"]:
            t = x["trade"]
            if x["value"] is None: continue
            row = [p["session"], round(x["share"], 4), round(x["pnl"], 2)]; trail = [q for q in t.get("trail", []) if q[0] != p["session"]] + [row]
            if trail != t.get("trail"): self.j.update_trade(t["id"], trail=trail); t["trail"] = trail
            o = desk.outlook(t, x["value"], C[t["sym"]], r, m.session, m); x["odds"] = o and {k: v for k, v in o.items() if k not in ("paths", "grid", "fan")}

    def _race(self, eq: float, day: str, keep: bool) -> None:
        """The first look opens the challenger's account with what the main account is worth. From then on the main account is also kept as an index, which a change of the account does not disturb."""
        q = self.j.get("race")
        if q is None: q = {"account": self.account, "base": eq, "now": 1., "since": day}; self.j.set("rival_start", eq); self.j.note(f"The challenger starts its own practice account with ${eq:,.0f}.")
        elif q["account"] != self.account: q |= {"account": self.account, "base": eq / q["now"]}
        q["now"] = eq / q["base"]; self.j.set("race", q)
        if keep: self.j.save_equity(RACE, day, q["now"])

    # ------------------------------------------------------------ the challenger

    def rival(self) -> dict:
        """What the challenger holds and would do now: same market, same risk level, its own money. Always at the worst quoted price."""
        with self.lock:
            if self.j.get("rival_start") is None: self._plan(False)
            st = self.status(); m = self.mind(); self._settle(m, st, SECOND); C = self.chains(); r = self.rate(); eq = self.equity(C, SECOND); p = desk.plan(m, C, self.j.trades(SECOND, "open"), eq, RIVAL.levels[self.level.key], r, self.warnings(True), rules=RIVAL); self._follow(p, C, m, r)
            if st["phase"] in ("decide", "closed"): self.j.save_equity(SECOND, p["session"], round(eq, 2))
            return p | {"phase": st["phase"], "next_decision": st["next_decision"].isoformat(), "decided": self.j.get("rival_done"), "start": self.j.get("rival_start"), "race": self.race(eq, p["session"]), "flow": m.flow, "around": m.around, "calendar": bond_calendar(m.session)}

    def race(self, eq: float, today: str) -> dict:
        """Both accounts since the day they started side by side, as multiples of what they had then; the last point is now. After DAYS trading days the one with the better return for its risk wins."""
        q = self.j.get("race"); start = self.j.get("rival_start"); a, b = ({x["d"]: x["v"] for x in self.j.equity(k)} for k in (RACE, SECOND)); d = sorted(a.keys() & b.keys()); born = date.fromisoformat(q["since"]); live = [] if today in d else [today]
        V = {"main": [1., *(a[x] for x in d), *(q["now"] for _ in live)], "rival": [1., *(b[x] / start for x in d), *(eq / start for _ in live)]}; now = {k: v[-1] for k, v in V.items()}
        def sharpe(v): r = np.diff(v[:len(d) + 1]) / v[:len(d)]; return float(r.mean() / r.std() * 252 ** .5) if len(d) > 20 and r.std() > 0 else None
        s = {k: sharpe(v) for k, v in V.items()}; return {"since": q["since"], "n": len(d), "days": [clock.add_sessions(born, -1).isoformat(), *d, *live], **V, "now": now, "sharpe": s, "length": DAYS, "ends": clock.add_sessions(born, DAYS - 1).isoformat(), "winner": max(s, key=lambda k: s[k] or -99) if len(d) >= DAYS else None}

    def rival_due(self) -> bool:
        """The challenger decides when the main account is through, on the closing quotes at the latest. It does so even if automatic trading is off: it only keeps a record."""
        st = self.status(); return self.j.get("rival_done") != st["session"].isoformat() and not self.due() and (st["phase"] == "closed" or (st["phase"] == "decide" and st["now"] >= st["next_decision"]))

    def rival_tick(self) -> bool:
        if time.monotonic() < self._rest or not self.rival_due(): return False
        s = self.status()["session"].isoformat()
        try:
            if self.rival_run(): self.j.set("rival_done", s); self._sore = None; return True
        except Exception as e:                       # whatever it is: the main account must never notice
            text = f"Challenger: {e}" if isinstance(e, (QuoteError, BrokerError, ActionError)) else f"Challenger: {type(e).__name__}: {e}"
            if text != self._sore: self.j.note(text, "warning"); self._sore = text
        self._rest = time.monotonic() + 60; return False

    def rival_run(self) -> bool:
        """Its daily decision. False = something had no quotes, so look again in a minute."""
        shut = self.status()["phase"] == "closed"; C = self.chains(); n = 0; p = self.rival(); blind = {e["sym"] for e in p["entries"] if e.get("blind")} | {x["trade"]["sym"] for x in p["exits"] if x["value"] is None or not C[x["trade"]["sym"]].live}
        for x in p["exits"]:
            if x["action"] == "EXIT" and x["trade"]["sym"] not in blind: self._close(x["trade"], x["value"]["sell"], x["reason"], x["why"]); n += 1
        for sym in [e["sym"] for e in p["entries"]]:
            e = next(x for x in self.rival()["entries"] if x["sym"] == sym)
            if e["action"] == "ENTER": k = e["ticket"]; self._opened(self._record(k, k["contracts"], k["worst"], "open", SECOND), k); n += 1
        if not n and not blind: self.j.note(f"Challenger: nothing to do on {p['session']}.")
        self.rival(); self.feed.emit("rival"); return shut or not blind

    def look(self, force: bool = False) -> dict:
        """Look at the market and tell everyone who is watching."""
        m = self.mind(force); self.feed.emit("mind", session=m.session.isoformat(), asof=m.asof.isoformat(), etf={s: self._view(m, s) for s in SYMS}); p = self.plan(); self.feed.emit("plan", plan=p); self._looked = time.monotonic()
        try: self.rival(); self.feed.emit("rival")
        except Exception as e: self.feed.emit("rival", trouble=f"{type(e).__name__}: {e}")                # the main account must never notice
        return p

    def _view(self, m, s):
        with self.lock: return m.view(s)

    def history(self) -> dict: m = self.mind(); return {s: m.past(s) for s in SYMS}

    def outlook(self, tid: int) -> dict:
        """The full picture of one open trade from here on: odds, surface and look-alike paths."""
        with self.lock:
            t = self.j.trade(tid); C = self.chains()
            if not t or t["status"] not in ("open", "closing") or t["sym"] not in C: raise ActionError("This trade is not open.")
            v = desk.mark(t, C[t["sym"]], self.rate()); o = v and desk.outlook(t, v, C[t["sym"]], self.rate(), self.mind().session, self.mind())
            if not o: raise ActionError("There is no live picture of this trade right now.")
            return {"trade": t, "odds": o}

    def replay(self, year: int) -> dict:
        """One past year, day by day, as the filter saw it."""
        m = self.mind()
        with self.lock:
            if year not in self.brain.years or not np.isfinite(m.rows["SPY"].score[m.rows["SPY"].date.dt.year == year]).any(): raise ActionError("There is no replay for that year.")
            q = m.rows["SPY"]; return {"year": year, "days": [d.strftime("%Y-%m-%d") for d in q.date[q.date.dt.year == year]], "models": [NAMES[k] for k in KINDS], "etf": {s: m.replay(s, self.brain.years[year]) for s in SYMS}}

    # ------------------------------------------------------------ opening and closing trades

    def _ticket(self, ticket_id: str) -> dict:
        for e in self.plan()["entries"]:
            if e.get("ticket", {}).get("id") == ticket_id: return e["ticket"]
        raise ActionError("Prices moved and this trade changed. Look at the updated card and try again.")

    def _record(self, k: dict, n: int, net: float, status: str, account: str | None = None) -> int:
        c = desk.costs(k["legs"], net); odds = {x: k["odds"][x] for x in ("p_target", "p_stop", "p_time", "p_win", "expected", "held", "days", "since")} if "odds" in k else None; return self.j.add_trade(account=account or self.account, sym=k["sym"], engine=k["engine"], score=k["score"], status=status, opened=self.status()["session"].isoformat(), contracts=n, **c, net=net, odds=odds, **{x: k[x] for x in KEEP})

    def enter(self, ticket_id: str, n: int | None = None, price: float | None = None, wait: bool = False) -> int:
        """Open the suggested trade. `price` is the net debit you actually got (built-in account only); default = worst quoted price."""
        with self.lock:
            k = self._ticket(ticket_id); n = int(n or k["contracts"])
            if not 1 <= n <= 10_000: raise ActionError("The number of contracts must be at least 1.")
            self.feed.emit("sending", ticket=k | {"contracts": n}, account=self.account)
            if self.account == "builtin":
                net = k["worst"] if price is None else float(price)
                if abs(net - k["mid"]) > max(.5 * abs(k["mid"]), .25): raise ActionError(f"That is far from the current market: you entered {desk.price_text(net)} per share, and the market says {desk.price_text(k['mid'])}. Check the price and whether you paid or received it.")
                tid = self._record(k, n, net, "open"); self._opened(tid, k); return tid
            self._need_open_market(); a = self.broker().account(); need = 3 if len(k["legs"]) > 1 else 2
            if a["blocked"]: raise ActionError("Alpaca has blocked trading on this account.")
            if a["level"] < need: raise ActionError(f"This paper account has options level {a['level']}. This trade needs level {need}; change it on alpaca.markets under account settings.")
            tid = self._record(k, n, k["mid"], "opening")
        return self._run(lambda i: self._send_open(i, k), tid, wait)

    def _opened(self, tid: int, k: dict | None) -> None:
        t = self.j.trade(tid); second = t["account"] == SECOND; self.j.note(f"{'Challenger: o' if second else 'O'}pened {t['contracts']} × {desk.title(t)} ({desk.price_text(t['net'])} per share).")
        if not second: self.feed.emit("entered", trade=t, ticket=k and k | {"contracts": t["contracts"]})

    def exit(self, tid: int, price: float | None = None, wait: bool = False, reason: str | None = None, why: str = "you") -> int:
        """Close a trade. `price` is the net amount per share you received (negative if you had to pay)."""
        with self.lock:
            t = self.j.trade(tid)
            if not t or t["status"] != "open" or t["account"] != self.account: raise ActionError("This trade is not open.")
            if self.account == "builtin":
                C = self.chains()
                if price is None:
                    v = desk.mark(t, C[t["sym"]], self.rate()) if t["sym"] in C and C[t["sym"]].live else None
                    if v is None: raise ActionError("There is no live quote for this trade right now. Close it while the market is open, or type the price you got.")
                    value = v["sell"]
                else: value = float(price) - desk.FEE * sum(g["qty"] for g in t["legs"])
                self._close(t, value, reason or "Closed by you", why); return tid
            self._need_open_market(); self.j.update_trade(tid, status="closing", reason=reason or "Closed by you", why=why)
        return self._run(self._send_close, tid, wait)

    def void(self, tid: int) -> None:
        """Remove a trade that was logged by mistake (kept in the file, no longer counted)."""
        t = self.j.trade(tid)
        if not t or t["account"] != "builtin" or t["status"] != "open": raise ActionError("Only open trades in the built-in account can be removed.")
        self.j.update_trade(tid, status="void", reason="Removed by you"); self.j.note(f"Removed trade #{tid} from the log.")

    def _need_open_market(self):
        if self.status()["phase"] == "closed": raise ActionError("The market is closed, so Alpaca cannot fill this now. Come back at about 3:45 pm New York time.")

    def _close(self, t: dict, value: float, reason: str, why: str = "you", day: str | None = None) -> None:
        pnl = round(100 * t["contracts"] * (t["entry"] + value), 2); share = (t["entry"] + value) / t["unit"]; day = day or self.status()["session"].isoformat(); trail = [q for q in t.get("trail", []) if q[0] < day] + [[day, round(share, 4), pnl]]
        self.j.update_trade(t["id"], status="closed", closed=day, closed_at=stamp(), exit=value, pnl=pnl, reason=reason, why=why, share=share, trail=trail); second = t["account"] == SECOND; self.j.note(f"{'Challenger: c' if second else 'C'}losed {t['contracts']} × {desk.title(t)}: {'+' if pnl >= 0 else '−'}${abs(pnl):,.0f}. {reason.rstrip('.')}.")
        if not second: self.feed.emit("closed", trade=self.j.trade(t["id"]))

    def _settle(self, m, st: dict, account: str | None = None) -> None:
        """Book trades whose options have expired, at the ETF's closing price on that day."""
        for t in self.j.trades(account or self.account, "open"):
            e = date.fromisoformat(t["expiry"])
            if e > m.session or (e == m.session and st["phase"] != "closed"): continue
            c = m.closes(t["sym"]); c = c[c.index <= pd.Timestamp(e)]; v = desk.settle(t, float(c.iloc[-1])); self._close(t, v, "Expired worthless, the whole credit is kept" if v == 0 and t["entry"] > 0 else "Expired", "expired" if v == 0 else "time", e.isoformat())

    # ------------------------------------------------------------ Alpaca orders (run in the background, one at a time)

    def _run(self, fn, tid: int, wait: bool) -> int:
        if wait: fn(tid)
        else: threading.Thread(target=fn, args=(tid,), daemon=True).start()
        return tid

    def _work(self, t: dict, closing: bool):
        def on(oid): self.j.update_trade(t["id"], order=oid); self.feed.emit("order", id=t["id"], sym=t["sym"], closing=closing)
        with self.sending: return work(self.broker(), t["legs"], t["contracts"], closing, f"oe{t['id']}{'c' if closing else 'o'}{int(time.time())}", [w * self._hurry for w in self.waits], on_order=on)

    def _send_open(self, tid: int, k: dict | None = None) -> None:
        t = self.j.trade(tid)
        try: f = self._work(t, False)
        except Exception as e: self.j.update_trade(tid, status="void", reason=str(e)); self.j.note(f"{t['sym']} order failed: {e}", "error"); self.feed.emit("missed", sym=t["sym"], reason=str(e)); return
        if f is None: self.j.update_trade(tid, status="void", reason="Not filled"); self.j.note(f"{t['sym']} order was not filled, even at the worst quoted price. No trade.", "warning"); self.feed.emit("missed", sym=t["sym"], reason="Not filled"); return
        self.j.update_trade(tid, status="open", contracts=f.contracts, net=f.net_debit, **desk.costs(t["legs"], f.net_debit)); self._opened(tid, k)

    def _send_close(self, tid: int) -> None:
        t = self.j.trade(tid); reason, why = t["reason"], t.get("why", "you")
        try: f = self._work(t, True)
        except Exception as e: self.j.update_trade(tid, status="open", reason=None); self.j.note(f"Could not close {t['sym']} trade #{tid}: {e}", "error"); return
        if f is None: self.j.update_trade(tid, status="open", reason=None); self.j.note(f"The order to close {t['sym']} trade #{tid} was not filled. It will try again, or close it on alpaca.markets.", "error"); return
        value = -f.net_debit - desk.FEE * sum(g["qty"] for g in t["legs"])
        if f.contracts < t["contracts"]:            # part of the trade is still open: book the closed part, keep the rest
            rest = t["contracts"] - f.contracts; keep = {k: v for k, v in t.items() if k not in ("id", "status", "contracts", "order", "reason", "why")}; self.j.add_trade(**keep, status="open", contracts=rest); self.j.update_trade(tid, contracts=f.contracts); t["contracts"] = f.contracts; self.j.note(f"Only {f.contracts} of the {t['sym']} contracts were closed; {rest} still open.", "warning")
        self._close(t, value, reason, why)

    def _reconcile(self, chains, rate: float) -> None:
        """Notice trades that were closed directly at Alpaca, and orders that were cut off by a restart."""
        if self.sending.locked(): return
        b = self.broker()
        for t in self.j.trades("alpaca", "opening", "closing"):
            if (datetime.fromisoformat(stamp()) - datetime.fromisoformat(t["opened_at"])).total_seconds() < 30 and t["status"] == "opening": continue
            if t.get("order"): b.cancel(t["order"])
            o = b.order(t["order"]) if t.get("order") else {"filled": 0}
            if t["status"] == "opening":
                if o["filled"]: self.j.update_trade(t["id"], status="open", contracts=o["filled"], net=o["price"], **desk.costs(t["legs"], o["price"]))
                else: self.j.update_trade(t["id"], status="void", reason="Interrupted before it was filled")
            elif o["filled"] >= t["contracts"]: self._close(t, -o["price"] - desk.FEE * sum(g["qty"] for g in t["legs"]), t["reason"] or "Closed", t.get("why", "you"))
            else: self.j.update_trade(t["id"], status="open", reason=None)
        live = self.j.trades("alpaca", "open")
        if not live: return
        have = b.held(); shared = [g["symbol"] for t in live for g in t["legs"]]
        for t in live:
            s = [g["symbol"] for g in t["legs"]]
            if not have & set(s) and all(shared.count(x) == 1 for x in s): v = desk.mark(t, chains[t["sym"]], rate) if t["sym"] in chains else None; self._close(t, v["sell"] if v else -t["entry"], "Closed outside this app" + ("" if v else ", result unknown"), "outside")

    # ------------------------------------------------------------ automation

    def due(self) -> bool:
        """Is it time for today's decision? 15 minutes before the close; the built-in account may also catch up afterwards, on closing quotes, until the next session opens."""
        st = self.status(); return bool(self.j.get("auto")) and self.j.get("auto_done") != st["session"].isoformat() and ((st["phase"] == "decide" and st["now"] >= st["next_decision"]) or (st["phase"] == "closed" and self.account == "builtin"))

    def auto_tick(self) -> bool:
        if time.monotonic() < self._retry or not self.due(): return False
        s = self.status()["session"].isoformat()
        try:
            if self.auto_run(): self.j.set("auto_done", s); return True
            self._retry = time.monotonic() + 60; return False
        except (QuoteError, BrokerError, ActionError) as e: self._retry = time.monotonic() + 60; self.j.note(f"Automatic trading will retry in a minute: {e}", "warning"); return False

    def auto_run(self) -> bool:
        """The daily decision: close what is due, then open what the filter wants. False = something had no quotes, so look again in a minute."""
        st = self.status(); shut = st["phase"] == "closed"; s = st["session"]
        if self._told != s: self._told = s; self.feed.emit("decision", session=s.isoformat())
        p = self.look(force=True); C = self.chains(); blind = {x for x in SYMS if x not in C or not C[x].live}; n = 0
        if len(blind) == len(SYMS):
            if not shut: raise QuoteError("there are no live option quotes right now.")
            self.j.note(f"No decision for {s:%b %-d}: the option quotes are switched off for the night. The next one is on {st['next_decision']:%A at %-I:%M %p} New York time."); return True
        orders = sum(e["action"] in ("EXIT", "ENTER") for e in p["exits"] + p["entries"]); self._hurry = min(1., 600 / max(orders * sum(self.waits), 1)); time.sleep(self.pause)      # all orders have to fit into ten minutes
        for e in p["exits"]:
            if e["action"] == "EXIT" and e["trade"]["status"] == "open" and e["trade"]["sym"] not in blind: self.exit(e["trade"]["id"], wait=True, reason=e["reason"], why=e["why"]); n += 1; time.sleep(self.pause)
        for sym in [e["sym"] for e in p["entries"]]:  # plan again after every trade: slots, money in use and equity have changed
            e = next(x for x in self.plan()["entries"] if x["sym"] == sym)
            if e["action"] == "ENTER": self.enter(e["ticket"]["id"], wait=True); n += 1; time.sleep(self.pause)
        if not n and not blind: self.j.note(f"Decision for {p['session']}: nothing to do.")
        self.look(); return shut or not blind

    pause = 0.                                        # seconds between actions; the app sets a few so that each one can be watched

    def again(self) -> dict:
        """Something was changed by hand: look again on the next beat, so that everyone who is watching sees it."""
        self._looked = -1e9; return {}

    def beat(self) -> None:
        """One turn of the endless loop: decide when it is time, otherwise keep the picture fresh. Unwatched, it looks once in a while so that marks and warnings stay current."""
        if self.auto_tick() or self.rival_tick(): return
        st = self.status(); wait = {"open": 60, "decide": 45, "closed": 900}[st["phase"]] if self.feed.watchers else {"open": 1800, "decide": 300, "closed": 7200}[st["phase"]]; key = (st["session"], st["phase"] == "closed")
        if time.monotonic() - self._looked >= wait or (self._mind and self._mind[0] != key): self.look()

    # ------------------------------------------------------------ settings

    def settings(self) -> dict: return {"account": self.account, "level": self.level.key, "levels": [{"key": x.key, "name": x.name, "call": x.call, "spread": x.spread, "cap": x.cap} for x in LEVELS.values()], "start": float(self.j.get("start")), "auto": bool(self.j.get("auto")), "min_hold": int(self.j.get("min_hold")), "alpaca": load_keys(self.keyfile) is not None}

    def update(self, level: str | None = None, auto: bool | None = None, account: str | None = None, start: float | None = None, min_hold: int | None = None) -> dict:
        if level is not None:
            if level not in LEVELS: raise ActionError("Unknown risk level.")
            self.j.set("level", level); self.j.note(f"Risk level set to {LEVELS[level].name.lower()}. It applies to new trades.")
        if account is not None:
            if account not in ("builtin", "alpaca") or (account == "alpaca" and not load_keys(self.keyfile)): raise ActionError("Connect an Alpaca paper account first.")
            if account != self.account: self.j.set("account", account); self.j.set("auto_done", None)
        if start is not None:
            self._balance(start)
            if self.j.trades("builtin", "open", "closed"): raise ActionError("The built-in account already has trades. Reset it to change the starting balance.")
            self.j.set("start", float(start)); self._archive(*(SECOND, RACE) if self.account == "builtin" else ())
        if min_hold is not None:
            if min_hold not in (1, 3): raise ActionError("Winners can be held for at least 1 or 3 days.")
            self.j.set("min_hold", min_hold)
        if auto is not None: self.j.set("auto", bool(auto)); self.j.note(f"Automatic trading turned {'on' if auto else 'off'}.")
        return self.settings()

    @staticmethod
    def _balance(x: float) -> None:
        if not 1_000 <= x <= 1e9: raise ActionError("The starting balance must be at least $1,000.")

    def reset_builtin(self, start: float) -> dict:
        """Start over. Old trades are kept in the file under an archive name."""
        self._balance(start); self._archive("builtin", *(SECOND, RACE) if self.account == "builtin" else ()); self.j.set("start", float(start)); self.j.set("auto_done", None); self.j.note(f"Built-in account restarted with ${start:,.0f}."); return self.settings()

    def _archive(self, *accounts: str) -> None:
        """Put the records of these accounts under another name. The challenger starts again together with the account it is compared with."""
        with self.lock:
            with self.j._db() as db:
                for a in accounts:
                    for t in ("trades", "equity"): db.execute(f"update {t} set account = ? where account = ?", (f"{a}-{datetime.now():%Y%m%d%H%M%S}", a))
            for k in ("race", "rival_start", "rival_done") if SECOND in accounts else (): self.j.set(k, None)

    def connect(self, key: str, secret: str) -> dict:
        key, secret = key.strip(), secret.strip()
        if not key or not secret: raise ActionError("Enter both the key and the secret.")
        a = self.make_broker(key, secret).account(); save_keys(self.keyfile, key, secret); self.j.set("account", "alpaca"); self.j.set("auto_done", None); self.j.note(f"Connected Alpaca paper account {a['number']}."); return a

    def disconnect(self) -> dict: self.keyfile.unlink(missing_ok=True); self.j.set("account", "builtin"); self.j.note("Disconnected Alpaca and deleted the saved keys."); return self.settings()
