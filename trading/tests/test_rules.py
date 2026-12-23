"""The trading calendar, the five market states and the exit rule."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optedge import config
from optedge.features.regime import FRESH_MAX, classify
from optedge.live import clock
from optedge.live.clock import ET
from optedge.live.signals import _exit, contracts_for, expiry_payoff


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


def test_counting_sessions():
    d = date(2026, 12, 21); assert clock.add_sessions(d, 5) == date(2026, 12, 29) and clock.sessions_since(d, date(2026, 12, 29)) == 5 and clock.add_sessions(date(2026, 12, 29), -5) == d


@pytest.mark.skipif(not (config.DATA / "bars.parquet").exists(), reason="research data not downloaded")
def test_calendar_matches_real_trading_days():
    b = pd.read_parquet(config.DATA / "bars.parquet", columns=["date", "sym"]); real = set(b[b.sym == "SPY"].date.dt.date); a, z = min(real), max(real); assert {a + timedelta(i) for i in range((z - a).days + 1) if clock.is_session(a + timedelta(i))} == real


# ---------------------------------------------------------------- market states

def series(tail, vix, vix3m=20., up=True):
    r = (.0008 if up else -.0012) + .008 * (-1.) ** np.arange(299); c = 100 * np.cumprod(np.r_[1., 1 + r, 1 + np.array(tail)]); i = pd.bdate_range("2020-01-01", periods=len(c)); v = np.full(len(c), 16.); v[len(c) - len(vix):] = vix; return pd.Series(c, i), pd.Series(v, i), pd.Series(vix3m, i)


def state(*a, **k): return classify(*series(*a, **k), FRESH_MAX).state


def test_the_five_states():
    assert state([0.], [16.]).iloc[-1] == "up" and state([0.], [16.], up=False).iloc[-1] == "down" and state([-.012] * 3, [18.] * 3).iloc[-1] == "dip" and state([-.03], [25.]).iloc[-1] == "panic" and state([-.03], [25.], up=False).iloc[-1] == "panic"
    assert state([-.012] * 3, [18.] * 3, up=False).iloc[-1] == "down"                                                    # a fall inside a downtrend is not a dip


def test_fear_is_fresh_for_five_days_then_stale():
    s = state([-.004] * 9, [25.] * 9).iloc[-9:]; assert list(s[:5]) == ["panic"] * 5 and set(s[5:]) == {"stale"}


def test_states_use_no_future_data():
    c, v, w = series([-.01, -.02, .01, .03, -.03, 0., 0., .02], [18, 25, 24, 19, 26, 22, 18, 17]); full = classify(c, v, w, FRESH_MAX).state
    for k in range(1, 8): assert classify(c[:-k], v[:-k], w[:-k], FRESH_MAX).state.iloc[-1] == full.iloc[-1 - k]


# ---------------------------------------------------------------- exits and sizes

def test_exit_is_never_before_day_three_and_never_after_day_five():
    r = np.random.default_rng(0); n = 4000; V, M, X = r.normal(0, .4, (n, 7)), r.normal(0, 1, (n, 7)), r.normal(0, .15, (n, 7)); S = r.choice(["panic", "dip", "up", "stale", "down"], (n, 7)).astype(object); d = _exit.exit_day(V, M, X, S); assert set(np.unique(d)) == {3, 4, 5}


def test_contracts_never_break_the_total_limit():
    r = np.random.default_rng(1)
    for _ in range(3000):
        eq, risk, size, one, used = r.uniform(5e3, 5e5), r.uniform(.005, .1), r.choice([.25, .5, 1.]), r.uniform(1, 60), r.uniform(0, .5); n, want = contracts_for(eq, risk, size, one, used * eq); assert n >= 0 and (n == 0 or used * eq + 100 * n * one <= min(12 * risk, .9) * eq + 1e-6) and abs(100 * n * one - want) <= 100 * one


def test_unlimited_risk_is_refused():
    with pytest.raises(ValueError): expiry_payoff([{"side": -1, "qty": 1, "right": 1, "strike": 100.}])
    assert expiry_payoff([{"side": -1, "qty": 1, "right": -1, "strike": 100.}, {"side": 1, "qty": 1, "right": -1, "strike": 90.}]) == (-10., 0.)
