"""The rules that trade, in one place. The backtest, the locked tests and the live system all use these numbers.

Version 2 (`CURRENT`) trades the main account. Every day at the close, for SPY and QQQ, the filter gives a score from 0 to 1.
  score >= 0.50  buy a call about three weeks out            (engine "calls")
  score <  0.50  sell a small, far-away one-week put spread  (engine "spreads")
Frozen on 2026-12-22 before any 2023-2026 result was seen (reports/PROTOCOL.md).

The challenger (`RIVAL`) races against it, each on a practice account of its own, to find out live whether it is better. Same two trades, but
  the size of a call depends on what 60/40 funds have to do (filter/flows.py) instead of on the score, and
  two small trades in long Treasury bonds (TLT) are added around the end of every month (engines "bondcalls" and "bondputs").
Frozen on 2026-12-23, after its parts had been tested on 2023-2026: only what happens from then on counts as proof.

Every trade has a target, a stop and a time limit.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .live.clock import add_sessions, left_in_month

SYMS = ("SPY", "QQQ")           # the ETFs the filter scores
BOND = "TLT"


@dataclass(frozen=True)
class Engine:
    key: str
    name: str
    legs: tuple                 # (side, right, |delta|, quantity)
    days: tuple                 # days to expiry: wanted, fewest, most
    target: float               # sell when up this much ...
    stop: float                 # ... or down this much
    of: str                     # ... as a share of this: "premium" paid or "credit" received
    sessions: int               # longest hold, in trading days (or expiry, whichever comes first)


CALLS = Engine("calls", "Call", ((1, 1, .20, 1),), (21, 17, 26), .50, .60, "premium", 5)
SPREADS = Engine("spreads", "Put spread", ((-1, -1, .10, 1), (1, -1, .03, 1)), (8, 7, 11), .90, 2.0, "credit", 10)
BOND_CALLS = Engine("bondcalls", "Bond call", ((1, 1, .65, 1),), (16, 6, 26), 1.0, .75, "premium", 3)      # bought three sessions before the last one of the month, sold at the last close
BOND_PUTS = Engine("bondputs", "Bond put", ((1, -1, .65, 1),), (16, 6, 26), 1.0, .75, "premium", 5)        # bought at that close if stocks beat bonds in that month, sold five sessions later
ENGINES = {e.key: e for e in (CALLS, SPREADS, BOND_CALLS, BOND_PUTS)}

CUT = .50                       # which engine is in charge
STEPS = (.67, .80)              # version 2: twice the size from the first, three times from the second
HUNGRY = .67                    # challenger: twice the size when 60/40 funds hold fewer stocks than on this share of the last three years
OPEN = 5                        # open trades per ETF and engine; at most one new one a day


@dataclass(frozen=True)
class Level:
    """How much of the account goes into one trade, and the most that may be tied up in put spreads."""
    key: str
    name: str
    call: float                 # premium per size unit
    spread: float               # margin per spread trade
    cap: float                  # margin of all spreads together
    bondcall: float = 0.        # premium of the month's bond call
    bondput: float = 0.         # premium of the month's bond put


@dataclass(frozen=True)
class Rules:
    key: str
    name: str
    levels: dict
    flows: bool                 # size calls by the needs of 60/40 funds instead of by score
    bonds: bool                 # trade TLT around the end of the month


def _by_key(*x): return {l.key: l for l in x}


LEVELS = _by_key(Level("careful", "Careful", .004, .05, .25), Level("standard", "Standard", .0075, .08, .40), Level("aggressive", "Aggressive", .0125, .10, .50))
CURRENT = Rules("current", "Version 2", LEVELS, False, False)
RIVAL = Rules("rival", "Challenger", _by_key(Level("careful", "Careful", .0055, .05, .25, .03, .012), Level("standard", "Standard", .0105, .08, .40, .06, .024), Level("aggressive", "Aggressive", .017, .10, .50, .09, .036)), True, True)
CAP_PREMIUM, CAP_TOTAL = .45, .95
RACE = 250                      # trading days after which the rules with the better return for their risk (Sharpe ratio) take over
STRETCH = 3.0                   # one contract may cost up to three times the wanted amount, so that small accounts can trade at all


def engine_for(score: float) -> Engine: return CALLS if score >= CUT else SPREADS


def units(engine: Engine, score: float | None, rules: Rules = CURRENT, hunger: float | None = None) -> int:
    if engine is not CALLS: return 1
    return 1 + (hunger is not None and hunger >= HUNGRY) if rules.flows else 1 + sum(score >= s for s in STEPS)


def bond_engine(session: date) -> Engine | None:
    """The bond trade that may be opened at the close of this day. The put also needs a month in which stocks were ahead (flows.lead)."""
    return {BOND_CALLS.sessions: BOND_CALLS, 0: BOND_PUTS}.get(left_in_month(session))


def next_bond_day(session: date) -> date:
    """The next day after this one with a possible bond trade."""
    d = add_sessions(session, 1)
    while bond_engine(d) is None: d = add_sessions(d, 1)
    return d


def bond_calendar(session: date) -> list[dict]:
    """The trading days from the last one of the month before to a week into the next month, and what the two bond trades do on each: buy, hold or sell."""
    d = add_sessions(session.replace(day=1), -1); n = left_in_month(add_sessions(d, 1)) + 1; out = []; step = lambda i, a, z: None if i < a or i > z else "buy" if i == a else "sell" if i == z else "hold"
    for i in range(n + BOND_PUTS.sessions + 1): out.append({"d": d.isoformat(), "n": i, "call": step(i, n - BOND_CALLS.sessions, n), "put": step(i, 0, BOND_PUTS.sessions) or step(i, n, n + BOND_PUTS.sessions)}); d = add_sessions(d, 1)
    return out


def contracts(equity: float, level: Level, engine: Engine, size: int, cost: float, premium: float, margin: float) -> tuple[int, str]:
    """Whole contracts to open when one costs `cost` dollars at risk, given what is already tied up. Also says what limited it."""
    want = {CALLS.key: level.call, SPREADS.key: level.spread, BOND_CALLS.key: level.bondcall, BOND_PUTS.key: level.bondput}[engine.key] * size * equity; n = int(want / cost + 1e-9); why = "size"
    if n == 0 and cost <= STRETCH * want: n = 1
    if n == 0: return 0, "small"
    room = min(CAP_TOTAL * equity - premium - margin, level.cap * equity - margin if engine is SPREADS else CAP_PREMIUM * equity - premium); fit = int(max(room, 0.) / cost + 1e-9)
    if fit < n: n, why = fit, "limit"
    return n, why
