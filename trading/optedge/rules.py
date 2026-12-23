"""The strategy that trades, in one place. The backtest, the locked tests and the live system all use these numbers.

Every day at the close, for SPY and QQQ, the filter gives a score from 0 to 1.
  score >= 0.50  buy a call about three weeks out            (engine "calls")
  score <  0.50  sell a small, far-away one-week put spread  (engine "spreads")
Each trade has a target, a stop and a time limit. Frozen on 2026-12-22 before any 2023-2026 result was seen (reports/PROTOCOL.md).
"""
from __future__ import annotations

from dataclasses import dataclass

SYMS = ("SPY", "QQQ")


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
ENGINES = {e.key: e for e in (CALLS, SPREADS)}

CUT = .50                       # which engine is in charge
STEPS = (.67, .80)              # calls: twice the size from the first, three times from the second
OPEN = 5                        # open trades per ETF and engine; at most one new one a day


@dataclass(frozen=True)
class Level:
    """How much of the account goes into one trade, and the most that may be tied up in put spreads."""
    key: str
    name: str
    call: float                 # premium per size unit
    spread: float               # margin per spread trade
    cap: float                  # margin of all spreads together


LEVELS = {x.key: x for x in (Level("careful", "Careful", .004, .05, .25), Level("standard", "Standard", .0075, .08, .40), Level("aggressive", "Aggressive", .0125, .10, .50))}
CAP_PREMIUM, CAP_TOTAL = .45, .95
STRETCH = 3.0                   # one contract may cost up to three times the wanted amount, so that small accounts can trade at all


def engine_for(score: float) -> Engine: return CALLS if score >= CUT else SPREADS


def units(engine: Engine, score: float) -> int: return 1 + sum(score >= s for s in STEPS) if engine is CALLS else 1


def contracts(equity: float, level: Level, engine: Engine, score: float, cost: float, premium: float, margin: float) -> tuple[int, str]:
    """Whole contracts to open when one costs `cost` dollars at risk, given what is already tied up. Also says what limited it."""
    want = (level.call if engine is CALLS else level.spread) * units(engine, score) * equity; n = int(want / cost + 1e-9); why = "size"
    if n == 0 and cost <= STRETCH * want: n = 1
    if n == 0: return 0, "small"
    room = min(CAP_TOTAL * equity - premium - margin, CAP_PREMIUM * equity - premium if engine is CALLS else level.cap * equity - margin); fit = int(max(room, 0.) / cost + 1e-9)
    if fit < n: n, why = fit, "limit"
    return n, why
