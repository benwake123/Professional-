"""The trading calendar, the frozen numbers, and the two promises that tie the live system to the backtest: same exits, same sizes."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optedge import config
from optedge.backtest.fast import barriers
from optedge.backtest.ladder import _run
from optedge.live import clock, desk
from optedge.live.clock import ET
from optedge.rules import CALLS, CAP_PREMIUM, CAP_TOTAL, LEVELS, SPREADS, STRETCH, contracts, engine_for, units


# ---------------------------------------------------------------- calendar

@pytest.mark.parametrize("d", ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25", "2021-12-24", "2027-07-05", "2025-01-09"])
def test_holidays(d): assert not clock.is_session(date.fromisoformat(d))


def test_new_year_on_a_saturday_is_not_moved(): assert clock.is_session(date(2021, 12, 31)) and clock.is_session(date(2010, 12, 31))


def test_early_closes(): assert [clock.close_time(date(*d)).hour for d in ((2026, 11, 27), (2026, 12, 24), (2025, 7, 3), (2026, 12, 23), (2026, 7, 2))] == [13, 13, 13, 16, 16]


def test_phases_through_a_day():
    at = lambda h, m, d=23: clock.status(datetime(2026, 12, d, h, m, tzinfo=ET))
    assert [at(*t)["phase"] for t in ((9, 0), (9, 30), (15, 29), (15, 30), (15, 59), (16, 0))] == ["closed", "open", "open", "decide", "decide", "closed"]
    assert at(9, 0)["session"] == date(2026, 12, 22) and at(16, 0)["session"] == date(2026, 12, 23) and at(16, 0)["next_decision"] == datetime(2026, 12, 24, 12, 45, tzinfo=ET) and at(16, 0)["early_close"]
    assert at(12, 0, 26)["session"] == date(2026, 12, 24) and at(12, 0, 26)["next_decision"].date() == date(2026, 12, 28)       # a Saturday


def test_other_time_zones_do_not_matter():
    from zoneinfo import ZoneInfo
    a = datetime(2026, 7, 1, 15, 46, tzinfo=ET); b = clock.status(a.astimezone(ZoneInfo("Asia/Tokyo"))); assert b["session"] == date(2026, 7, 1) and b["phase"] == "decide"


def test_counting_sessions(): d = date(2026, 12, 21); assert clock.add_sessions(d, 5) == date(2026, 12, 29) and clock.sessions_since(d, date(2026, 12, 29)) == 5 and clock.add_sessions(date(2026, 12, 29), -5) == d


@pytest.mark.skipif(not (config.DATA / "bars.parquet").exists(), reason="research data not downloaded")
def test_calendar_matches_real_trading_days():
    b = pd.read_parquet(config.DATA / "bars.parquet", columns=["date", "sym"]); real = set(b[b.sym == "SPY"].date.dt.date); a, z = min(real), max(real); assert {a + timedelta(i) for i in range((z - a).days + 1) if clock.is_session(a + timedelta(i))} == real


# ---------------------------------------------------------------- the frozen numbers

def test_the_rules_are_the_ones_that_were_tested():
    """Any change here means the published results no longer describe what trades."""
    assert (CALLS.legs, CALLS.days, CALLS.target, CALLS.stop, CALLS.sessions) == (((1, 1, .20, 1),), (21, 17, 26), .5, .6, 5) and (SPREADS.legs, SPREADS.target, SPREADS.stop) == (((-1, -1, .10, 1), (1, -1, .03, 1)), .9, 2.)
    assert {k: (x.call, x.spread, x.cap) for k, x in LEVELS.items()} == {"careful": (.004, .05, .25), "standard": (.0075, .08, .40), "aggressive": (.0125, .10, .50)} and (CAP_PREMIUM, CAP_TOTAL, STRETCH) == (.45, .95, 3.)
    assert [engine_for(x).key for x in (0., .49, .50, 1.)] == ["spreads", "spreads", "calls", "calls"] and [units(CALLS, x) for x in (.5, .66, .67, .79, .80, 1.)] == [1, 1, 2, 2, 3, 3]


def test_expiries_are_the_fridays_of_the_backtest():
    """fast.Tape.expiry decides in the backtest; desk.friday decides live."""
    from optedge.backtest.fast import Tape
    D = pd.bdate_range("2025-01-01", "2026-12-31"); t = Tape("SPY", D, *[None] * 10); epoch = date(1970, 1, 1)
    for dte, e in ((21, CALLS), (7, SPREADS)): assert [epoch + timedelta(int(x)) for x in t.expiry(dte)] == [desk.friday(d.date(), e) for d in D]


def test_a_holiday_friday_uses_the_thursday():
    s = date(2026, 12, 22); listed = [date(2026, 12, d) for d in (23, 24, 28, 29, 30, 31)] + [date(2027, 1, 8), date(2027, 1, 15), date(2027, 1, 22)]; assert desk.pick_expiry(listed, s, SPREADS) == date(2026, 12, 31) and desk.pick_expiry(listed, s, CALLS) == date(2027, 1, 15) and desk.pick_expiry(listed[:3], s, CALLS) is None


# ---------------------------------------------------------------- same exits and sizes as the backtest

@pytest.mark.parametrize("eng", [CALLS, SPREADS])
def test_exits_match_the_backtest(eng):
    """Random profit paths through the live rule and through the backtest's barrier code: same day, same result."""
    r = np.random.default_rng(3); n = 1500; opened = date(2026, 6, 1); exp = date(2026, 6, 26) if eng is CALLS else date(2026, 6, 12); H = clock.sessions_since(opened, exp); unit = r.uniform(.3, 5, n); share = np.cumsum(r.normal(0, .25 if eng is CALLS else .5, (n, H)), 1); V = share * unit[:, None]; R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), unit, np.array([eng.target]), np.array([eng.stop]), np.array([min(eng.sessions, H)]), np.array([1]), 0., np.ones(1, int)); early = 0
    for i in range(n):
        t = {"engine": eng.key, "opened": opened.isoformat(), "expiry": exp.isoformat(), "entry": 1., "unit": unit[i], "legs": [{"side": -1, "strike": 100.}]}
        for h in range(1, H + 1):
            e = desk.exit_check(t, clock.add_sessions(opened, h), {"sell": V[i, h - 1] - 1., "spot": 100.2})
            if e["action"] == "EXIT": break
        assert h == X[i, 0] and V[i, h - 1] == pytest.approx(R[i, 0], abs=1e-5); early += h < X[:, 0].max()
    assert early > .3 * n


def test_sizes_match_the_backtest():
    """A month of random signals through the live sizing rule and through the backtest's account."""
    rng = np.random.default_rng(5)
    for level in LEVELS.values():
        for start in (6_000., 25_000., 100_000.):
            N = 60; day0 = np.sort(rng.integers(0, 25, N)); hold = rng.integers(1, 8, N); kind = rng.integers(0, 2, N); score = np.where(kind == 0, rng.uniform(.5, 1, N), rng.uniform(0, .5, N)); cost = np.where(kind == 0, rng.uniform(80, 500, N), rng.uniform(600, 2600, N)); u = np.array([units(engine_for(s), s) for s in score], float); path = rng.normal(0, .15, (N, 10)).cumsum(1) * cost[:, None]
            eq, n, at, _, _ = _run(day0, day0 + hold, kind, u, cost, path, 40, start, np.array([level.call, level.spread]), CAP_PREMIUM, level.cap, CAP_TOTAL, STRETCH, 10 ** 6, 0., 1.); live = []
            for i in range(N):
                live = [j for j in live if day0[j] + hold[j] > day0[i]]; tied = [sum(n[j] * cost[j] for j in live if kind[j] == k) for k in (0, 1)]; assert contracts(eq[day0[i]], level, engine_for(score[i]), score[i], cost[i], *tied)[0] == n[i]
                if n[i]: live.append(i)


# ---------------------------------------------------------------- money

def test_costs_of_both_trades():
    c = desk.costs([{"side": 1, "qty": 1, "right": 1, "strike": 750.}], 2.41); assert c["entry"] == pytest.approx(-2.4105) and c["maxloss"] == c["unit"] == pytest.approx(2.4105) and c["maxgain"] is None
    c = desk.costs([{"side": -1, "qty": 1, "right": -1, "strike": 703.}, {"side": 1, "qty": 1, "right": -1, "strike": 682.}], -.65); assert c["entry"] == c["unit"] == pytest.approx(.649) and c["maxloss"] == pytest.approx(20.351) and c["maxgain"] == pytest.approx(.649)
    with pytest.raises(ValueError): desk.costs([{"side": -1, "qty": 1, "right": 1, "strike": 100.}], -1.)
