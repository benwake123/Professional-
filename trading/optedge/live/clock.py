"""New York trading calendar, computed offline (tests check it against 18 years of real trading dates)."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OPEN, CLOSE, EARLY = time(9, 30), time(16, 0), time(13, 0)
DECIDE_MINUTES = 30          # the decision window is the last half hour of trading
# Closures no rule can predict: storms and days of mourning.
SPECIAL = {date(2004, 6, 11), date(2007, 1, 2), date(2012, 10, 29), date(2012, 10, 30), date(2018, 12, 5), date(2025, 1, 9)}


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(1)
    return last - timedelta((last.weekday() - weekday) % 7)


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    e = (32 + 2 * (b % 4) + 2 * (c // 4) - d - c % 4) % 7
    f = d + e - 7 * ((a + 11 * d + 22 * e) // 451) + 114
    return date(y, f // 31, f % 31 + 1)


def _observed(d: date) -> date:
    return d - timedelta(1) if d.weekday() == 5 else d + timedelta(1) if d.weekday() == 6 else d


@lru_cache(maxsize=None)
def holidays(year: int) -> frozenset[date]:
    h = {_nth(year, 1, 0, 3), _nth(year, 2, 0, 3), _easter(year) - timedelta(2), _nth(year, 5, 0, -1), _observed(date(year, 7, 4)),
         _nth(year, 9, 0, 1), _nth(year, 11, 3, 4), _observed(date(year, 12, 25))}
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:                       # a Saturday New Year's Day is not made up on Friday
        h.add(_observed(new_year))
    if year >= 2022:
        h.add(_observed(date(year, 6, 19)))
    return frozenset(h | {d for d in SPECIAL if d.year == year})


def is_session(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


def close_time(d: date) -> time:
    early = {_nth(d.year, 11, 3, 4) + timedelta(1), date(d.year, 12, 24), date(d.year, 7, 3)}
    return EARLY if d in early and is_session(d) else CLOSE


def add_sessions(d: date, n: int) -> date:
    """The n-th trading day after d (n may be negative)."""
    step = 1 if n >= 0 else -1
    while n:
        d += timedelta(step)
        if is_session(d):
            n -= step
    return d


def sessions_since(start: date, end: date) -> int:
    """Trading days after `start` up to and including `end`: the 'sessions held' count used by the exit rule."""
    n, d = 0, start
    while d < end:
        d += timedelta(1)
        n += is_session(d)
    return n


def left_in_month(d: date) -> int:
    """Trading days of this month after d."""
    end = date(d.year + d.month // 12, d.month % 12 + 1, 1); return sum(is_session(d + timedelta(i)) for i in range(1, (end - d).days))


def status(now: datetime | None = None) -> dict:
    """Where we are in the trading day, and which session the current prices belong to.

    phase: 'open'   market open, too early to decide
           'decide' last half hour, the time to act
           'closed' market closed; prices are from the last session
    """
    now = (now or datetime.now(ET)).astimezone(ET)
    d = now.date()
    if is_session(d) and now.time() >= OPEN:
        end = datetime.combine(d, close_time(d), ET)
        phase = "closed" if now >= end else "decide" if now >= end - timedelta(minutes=DECIDE_MINUTES) else "open"
        session = d
    else:
        phase, session = "closed", add_sessions(d, -1)
    nxt = session if phase != "closed" else add_sessions(session, 1)
    end = datetime.combine(nxt, close_time(nxt), ET)
    return {"now": now, "phase": phase, "session": session, "next_decision": end - timedelta(minutes=15), "next_close": end, "early_close": close_time(nxt) == EARLY}
