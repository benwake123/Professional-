"""The trading calendar, the frozen numbers, and the two promises that tie the live system to the backtest: same exits, same sizes."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optedge import config
from optedge.backtest.fast import barriers
from optedge.backtest.ladder import _run
from optedge.filter import flows, monthend
from optedge.filter.history import link
from optedge.filter.lookalike import Trade
from optedge.live import clock, desk
from optedge.live.clock import ET
from optedge.rules import BOND_CALLS, BOND_PUTS, CALLS, CAP_PREMIUM, CAP_TOTAL, CURRENT, HUNGRY, LEVELS, RIVAL, SPREADS, STRETCH, bond_calendar, bond_engine, contracts, engine_for, next_bond_day, units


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


def test_the_challenger_is_the_one_that_was_written_down():
    """Fixed on 2026-12-23, before it traded for the first time (reports/PROTOCOL.md)."""
    assert (BOND_CALLS.legs, BOND_PUTS.legs) == (((1, 1, .65, 1),), ((1, -1, .65, 1),)) and all((e.days, e.target, e.stop) == ((16, 6, 26), 1., .75) for e in (BOND_CALLS, BOND_PUTS)) and (BOND_CALLS.sessions, BOND_PUTS.sessions) == (3, 5)
    assert {k: (x.call, x.spread, x.cap, x.bondcall, x.bondput) for k, x in RIVAL.levels.items()} == {"careful": (.0055, .05, .25, .03, .012), "standard": (.0105, .08, .40, .06, .024), "aggressive": (.017, .10, .50, .09, .036)} and HUNGRY == .67
    assert [units(CALLS, .95, RIVAL, h) for h in (None, .1, .66, .67, 1.)] == [1, 1, 1, 2, 2] and units(SPREADS, .1, RIVAL, 1.) == 1 and units(CALLS, .95, CURRENT, 1.) == 3


def test_bond_days():
    d = lambda *x: bond_engine(date(*x)); assert d(2026, 12, 28) is d(2027, 1, 26) is BOND_CALLS and d(2026, 12, 31) is d(2027, 1, 29) is BOND_PUTS and [d(2026, 12, x) for x in (23, 24, 29, 30)] == [None] * 4 and next_bond_day(date(2026, 12, 23)) == date(2026, 12, 28) and next_bond_day(date(2026, 12, 28)) == date(2026, 12, 31)
    c = bond_calendar(date(2026, 12, 23)); does = {x["d"]: (x["call"], x["put"]) for x in c}; assert c[0]["d"] == "2026-11-30" and c[-1]["d"] == "2027-01-08" and does["2026-12-28"] == ("buy", None) and does["2026-12-31"] == ("sell", "buy") and does["2027-01-08"] == (None, "sell") and does["2026-12-07"] == (None, "sell") and does["2026-12-08"] == (None, None)


@pytest.mark.skipif(not (config.DATA / "bars.parquet").exists(), reason="research data not downloaded")
def test_bond_days_are_those_of_the_backtest():
    """On 18 years of real trading days: three sessions before the last one of the month, and that one."""
    b = pd.read_parquet(config.DATA / "bars.parquet", columns=["date", "sym"]); D = pd.DatetimeIndex(b[b.sym == "SPY"].date.sort_values()); end = np.flatnonzero(D.month[1:] != D.month[:-1]); want = {i - 3: BOND_CALLS for i in end} | {i: BOND_PUTS for i in end}; assert all(bond_engine(D[i].date()) is want.get(i) for i in range(3, end[-1] + 1)) and len(end) > 150


def test_expiries_are_the_fridays_of_the_backtest():
    """fast.Tape.expiry decides in the backtest; desk.friday decides live."""
    from optedge.backtest.fast import Tape
    D = pd.bdate_range("2025-01-01", "2026-12-31"); t = Tape("SPY", D, *[None] * 10); epoch = date(1970, 1, 1)
    for e in (BOND_CALLS, BOND_PUTS): assert all(desk.friday(d.date(), e) == min((d.date() + timedelta(n) for n in range(40) if (d + timedelta(n)).weekday() == 4), key=lambda f: abs((f - d.date()).days - 16)) for d in D)
    for dte, e in ((21, CALLS), (7, SPREADS)): assert [epoch + timedelta(int(x)) for x in t.expiry(dte)] == [desk.friday(d.date(), e) for d in D]


def test_a_holiday_friday_uses_the_thursday():
    s = date(2026, 12, 22); listed = [date(2026, 12, d) for d in (23, 24, 28, 29, 30, 31)] + [date(2027, 1, 8), date(2027, 1, 15), date(2027, 1, 22)]; assert desk.pick_expiry(listed, s, SPREADS) == date(2026, 12, 31) and desk.pick_expiry(listed, s, CALLS) == date(2027, 1, 15) and desk.pick_expiry(listed[:3], s, CALLS) is None


# ---------------------------------------------------------------- same exits and sizes as the backtest

@pytest.mark.parametrize("eng", [CALLS, SPREADS, BOND_CALLS, BOND_PUTS])
def test_exits_match_the_backtest(eng):
    """Random profit paths through the live rule and through the backtest's barrier code: same day, same result."""
    r = np.random.default_rng(3); n = 1500; opened = date(2026, 6, 1); exp = date(2026, 6, 12) if eng is SPREADS else date(2026, 6, 26); H = clock.sessions_since(opened, exp); unit = r.uniform(.3, 5, n); share = np.cumsum(r.normal(0, {"calls": .25, "spreads": .5}.get(eng.key, .7), (n, H)), 1); V = share * unit[:, None]; R, X = barriers(np.repeat(V[:, :, None], 4, 2).astype(np.float32), unit, np.array([eng.target]), np.array([eng.stop]), np.array([min(eng.sessions, H)]), np.array([1]), 0., np.ones(1, int)); early = 0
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
                live = [j for j in live if day0[j] + hold[j] > day0[i]]; tied = [sum(n[j] * cost[j] for j in live if kind[j] == k) for k in (0, 1)]; assert contracts(eq[day0[i]], level, engine_for(score[i]), int(u[i]), cost[i], *tied)[0] == n[i]
                if n[i]: live.append(i)


# ---------------------------------------------------------------- money

def test_costs_of_both_trades():
    c = desk.costs([{"side": 1, "qty": 1, "right": 1, "strike": 750.}], 2.41); assert c["entry"] == pytest.approx(-2.4105) and c["maxloss"] == c["unit"] == pytest.approx(2.4105) and c["maxgain"] is None
    c = desk.costs([{"side": -1, "qty": 1, "right": -1, "strike": 703.}, {"side": 1, "qty": 1, "right": -1, "strike": 682.}], -.65); assert c["entry"] == c["unit"] == pytest.approx(.649) and c["maxloss"] == pytest.approx(20.351) and c["maxgain"] == pytest.approx(.649)
    with pytest.raises(ValueError): desk.costs([{"side": -1, "qty": 1, "right": 1, "strike": 100.}], -1.)


# ---------------------------------------------------------------- what the challenger reads

def days(n, start="2024-01-02"): return pd.DatetimeIndex([clock.add_sessions(date.fromisoformat(start), i) for i in range(n)])


def test_mixed_funds_drift_and_jump_back():
    """Stocks rise 1% a day, bonds stand still. A fund that allows no drift is back at 60% every day, one that allows two points is let go for nine days."""
    i = days(40); s, b = pd.Series(1.01 ** np.arange(40), i), pd.Series(1., i); F = flows.funds(s, b); step = 100 * (.6 * 1.01 / (.6 * 1.01 + .4) - .6); assert F[0].iloc[1:].to_numpy() == pytest.approx(60 + step) and F[20].max() == pytest.approx(62.13, abs=.01) and F[20].iloc[1:10].is_monotonic_increasing and (F[20].diff() < -1.5).sum() == 4 and flows.gap(s, b).iloc[-1] > 0


def test_hunger_is_high_after_stocks_have_fallen():
    i = days(600); r = np.random.default_rng(1).normal(0, .008, 600); r[-6:] = -.02; s, b = pd.Series(np.cumprod(1 + r), i), pd.Series(1., i); h = flows.hunger(flows.gap(s, b)); assert h.iloc[-1] > .95 and h.iloc[:flows.LEAST - 1].isna().all() and h.dropna().between(0, 1).all()
    r[-6:] = .02; assert flows.hunger(flows.gap(pd.Series(np.cumprod(1 + r), i), b)).iloc[-1] < .05


def test_the_lead_is_measured_on_the_fifteenth_day():
    i = days(64); s, b = pd.Series(100., i), pd.Series(100., i); m = i.to_period("M"); feb = np.flatnonzero(m == "2024-02"); s.iloc[feb[14]:] = 103.; b.iloc[feb[14]:] = 101.; x = flows.lead(s, b); assert x[i[feb[-1]]] == pytest.approx(2.) and x.index[-1] == pd.Timestamp("2024-03-28") and pd.Timestamp("2024-01-31") not in x.index; mar = np.flatnonzero(m == "2024-03"); assert flows.lead(s[: mar[15] + 1], b[: mar[15] + 1]).index[-1] == i[mar[15]] and flows.lead(s[: mar[13] + 1], b[: mar[13] + 1]).index[-1] == i[feb[-1]]      # a month under way counts from its fifteenth day
    t = flows.today(s.iloc[: feb[9] + 1], b.iloc[: feb[9] + 1], b.iloc[: feb[9] + 1]); assert t["lead"] is None and t["day"] == 10 and flows.today(s, b, b.iloc[:-1]) is None      # ten days in: too early to compare. A bond price that is a day old: no signal at all


def test_odds_of_a_bond_trade_come_from_past_month_ends():
    """Bonds that always fall right after the last close of the month: a put wins every time, but only months with stocks ahead are looked at."""
    i = days(700, "2022-01-03"); m = i.to_period("M"); first = np.r_[False, m[1:] != m[:-1]]; r = np.where(first, -.02, .0009 + .001 * (-1.) ** np.arange(700)); c = pd.Series(90 * np.cumprod(1 + r), i); e = i[np.flatnonzero(m[1:] != m[:-1])]; leads = pd.Series(np.where(np.arange(len(e)) % 2, 1., -1.), e)
    leg = {"side": 1, "right": -1, "strike": 90., "qty": 1, "iv": .13, "days": 15, "bid": 1.2, "ask": 1.23}; o = monthend.forecast(c, leads, .04, 90., Trade([leg], -1.2305, 1.2305, 1., .75, np.array([14., 11., 10., 9., 8.]))); assert o["p_win"] > .95 and abs(o["days"] - len(e) / 2) <= 4 and o["p_target"] + o["p_stop"] + o["p_time"] == pytest.approx(1) and len(o["fan"]) == 5 and len(o["grid"]["value"]) == 6
    p = monthend.picture(c, leads); assert p["days"][6] == 0 and p["ahead"][6] == 0 and p["ahead"][7] == pytest.approx(-2, abs=.05) and p["ahead"][5] < 0


def test_downloads_from_before_and_after_a_dividend_fit_together():
    row = lambda s, d, x: {"sym": s, "date": pd.Timestamp(d), "open": x, "high": x, "low": x, "close": x}; old = pd.DataFrame([row("TLT", "2026-12-01", 90.), row("TLT", "2026-12-02", 91.), row("SPY", "2026-12-02", 700.)]); new = pd.DataFrame([row("TLT", "2026-12-02", 90.09), row("TLT", "2026-12-03", 90.5), row("SPY", "2026-12-02", 690.)]); j = link(new, old).set_index(["sym", "date"]).close
    assert j["TLT"].to_list() == pytest.approx([91., 90.5 * 91 / 90.09]) and j["SPY"].iloc[0] == 690. and new.close.iloc[0] == 90.09


def test_a_day_that_yahoo_lost_is_rebuilt_from_half_hour_bars(monkeypatch):
    """On 2026-12-23 the daily bars of the day before were missing for every ticker."""
    from optedge.filter import history
    i = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-23"], tz="America/New_York"); d = pd.DataFrame({"Open": 1., "High": 2., "Low": .5, "Close": [10., 11., 12.], "Adj Close": [9.9, 10.89, 12.]}, i); t = pd.DatetimeIndex(["2026-12-21 15:30", "2026-12-22 09:30", "2026-12-22 12:00", "2026-12-22 15:30"], tz="America/New_York"); asked = []
    monkeypatch.setattr(history, "half_hours", lambda k: asked.append(k) or pd.DataFrame({"Open": [1., 20., 21., 22.], "High": [1., 21., 25., 23.], "Low": [1., 19., 20., 21.], "Close": [1., 21., 22., 23.]}, t)); monkeypatch.setattr(history, "_HALF", {})
    x = history.bars(d, "SPY", date(2026, 12, 18), date(2026, 12, 22)); assert x.loc["2026-12-22"].to_list() == [20., 25., 19., 23.] and len(x) == 4 and x.index.is_monotonic_increasing and x.index.tz is None and history.bars(d, "TLT", date(2026, 12, 18), date(2026, 12, 22)).close.to_list() == pytest.approx([9.9, 10.89, 23., 12.])
    history.bars(d, "SPY", date(2026, 12, 18), date(2026, 12, 22)); assert asked == ["SPY", "TLT"] and len(history.bars(d, "QQQ", date(2026, 12, 21), date(2026, 12, 21))) == 3 and asked == ["SPY", "TLT"]      # asked once per ticker, and not at all when nothing is missing
