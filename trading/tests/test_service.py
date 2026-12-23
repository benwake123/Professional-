"""Whole trade cycles on a made-up market: what gets opened, when it is closed, and whether the money adds up."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from optedge.app.server import plain
from optedge.live import clock, desk, quotes
from optedge.live.quotes import QuoteError
from optedge.live.service import ActionError, Service
from optedge.rules import CALLS, LEVELS, RIVAL, SPREADS
from tests.fakes import START, FakeAlpaca, Market, Scores

LOW, HIGH = {"SPY": .30, "QQQ": .20}, {"SPY": .70, "QQQ": .55}


def service(tmp_path, m, say=LOW, broker=None, auto=False, flow=None):
    s = Service(tmp_path, source=m, make_broker=lambda k, x: broker, now=lambda: m.now, waits=(0, 0, 0), brain=Scores(say, flow)); s.j.set("auto", auto)
    if broker: s.connect("K", "S")
    return s


def entry(p, sym="SPY"): return next(e for e in p["entries"] if e["sym"] == sym)
def day(n): return clock.add_sessions(START, n)
def open_(s, sym="SPY", **k): return s.enter(entry(s.plan(), sym)["ticket"]["id"], **k)


# ---------------------------------------------------------------- opening

def test_a_low_score_sells_a_small_far_put_spread(tmp_path):
    s = service(tmp_path, Market()); e = entry(s.plan()); k = e["ticket"]; a, b = k["legs"]; assert e["action"] == "ENTER" and e["engine"] == "spreads" and [(g["side"], g["right"]) for g in k["legs"]] == [(-1, -1), (1, -1)]
    assert k["expiry"] == "2026-06-12" and abs(-a["delta"] - .10) < .02 and abs(-b["delta"] - .03) < .012 and k["spot"] > a["strike"] > b["strike"] and k["worst"] < 0 and k["unit"] == pytest.approx(-k["worst"] - .001) and k["maxloss"] == pytest.approx(a["strike"] - b["strike"] - k["unit"])
    assert k["contracts"] == int(.08 * 100_000 / k["one"]) and k["risk_dollars"] <= 8_000 and k["stop_dollars"] == pytest.approx(200 * k["contracts"] * k["unit"]) and k["last_day"] == "2026-06-12"
    s.enter(k["id"]); assert entry(s.plan())["action"] == "DONE" and s.settings()["level"] == "standard"


def test_a_high_score_buys_calls_and_a_higher_one_buys_more(tmp_path):
    n = {}
    for x in (.55, .70, .85): k = entry(service(tmp_path / str(x), Market(), {"SPY": x, "QQQ": .1}).plan())["ticket"]; n[x] = k["contracts"]; g = k["legs"][0]; assert k["engine"] == "calls" and len(k["legs"]) == 1 and g["right"] == g["side"] == 1 and abs(g["delta"] - .20) < .03 and 17 <= k["days"] <= 26 and k["maxgain"] is None and k["unit"] == k["maxloss"] == pytest.approx(g["ask"] + .0005)
    one = k["one"]; assert [n[.55], n[.70], n[.85]] == [int(.0075 * u * 1e5 / one) for u in (1, 2, 3)]


def test_risk_levels_change_the_size(tmp_path):
    s = service(tmp_path, Market()); n = {}
    for x in LEVELS: s.update(level=x); n[x] = entry(s.plan())["ticket"]["contracts"]
    assert n["careful"] < n["standard"] < n["aggressive"]
    with pytest.raises(ActionError): s.update(level="insane")


def test_the_money_for_spreads_is_never_exceeded_and_never_more_than_five_are_open(tmp_path):
    m = Market(path=[.0] * 12); s = service(tmp_path, m, auto=True); top = 0
    for i in range(12):
        m.go(day(i)); s.auto_tick(); live = s.j.trades("builtin", "open"); top = max(top, s.equity(s.chains())); assert 0 < desk.used(live)[1] <= .4 * top + 100 and all(sum(t["sym"] == x for t in live) <= 5 for x in ("SPY", "QQQ"))
    assert len(live) >= 4


def test_a_small_account_is_told_so(tmp_path):
    s = service(tmp_path, Market()); s.update(start=2_000); e = entry(s.plan()); assert e["action"] == "TOO_SMALL" and "too much for this account" in e["reason"]


def test_a_spread_that_pays_nothing_is_skipped(tmp_path):
    m = Market(half=.4); e = entry(service(tmp_path, m).plan()); assert e["action"] == "WAIT"


def test_changed_ticket_and_silly_price_are_refused(tmp_path):
    m = Market(path=[.03]); s = service(tmp_path, m); k = entry(s.plan())["ticket"]
    with pytest.raises(ActionError, match="far from the current market"): s.enter(k["id"], price=5.)
    m.go(day(1))
    with pytest.raises(ActionError, match="Prices moved"): s.enter(k["id"])


def test_own_fill_price_and_removal(tmp_path):
    s = service(tmp_path, Market()); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], n=2, price=k["mid"] - .02); t = s.j.trade(tid); assert t["contracts"] == 2 and t["entry"] == pytest.approx(-(k["mid"] - .02) - .001) and t["unit"] == t["entry"]
    s.void(tid); assert s.equity(s.chains()) == 100_000 and entry(s.plan())["action"] == "ENTER"


# ---------------------------------------------------------------- closing

def test_a_call_is_sold_at_its_target_and_the_money_adds_up(tmp_path):
    m = Market(path=[.012, .001]); s = service(tmp_path, m, HIGH); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"]); n = k["contracts"]; now = s.equity(s.chains()) - 100_000; g = k["legs"][0]; assert now == pytest.approx(-100 * n * (g["ask"] - g["bid"] + 2 * .0005), abs=.02)      # opening costs exactly one round trip of spread and fees
    x = s.plan()["exits"][0]; assert x["action"] == "HOLD" and x["why"] == "new"; m.go(day(1)); x = s.plan()["exits"][0]; assert x["action"] == "EXIT" and x["why"] == "target" and x["share"] >= .5 and x["day"] == 1
    s.exit(tid); t = s.j.trade(tid); assert t["status"] == "closed" and t["pnl"] == pytest.approx(x["pnl"], abs=.02) and s.equity(s.chains()) == pytest.approx(100_000 + t["pnl"], abs=.02); s2 = Service(tmp_path, source=m, now=lambda: m.now, brain=Scores(HIGH)); assert s2.j.trade(tid)["pnl"] == t["pnl"]      # still there after a restart


def test_a_call_is_stopped_out(tmp_path):
    m = Market(path=[-.02]); s = service(tmp_path, m, HIGH); tid = open_(s); m.go(day(1)); x = s.plan()["exits"][0]; assert x["action"] == "EXIT" and x["why"] == "stop" and x["share"] <= -.6; s.exit(tid); t = s.j.trade(tid); assert -100 * t["contracts"] * t["maxloss"] <= t["pnl"] < 0


def test_a_call_is_out_after_five_sessions_and_day_one_is_not_day_five(tmp_path):
    m = Market(path=[.002, .0015, .002, .0015, .002, 0]); s = service(tmp_path, m, HIGH); open_(s); seen = []
    for i in range(1, 6): m.go(day(i)); x = s.plan()["exits"][0]; seen.append((x["action"], x["why"]))
    assert seen[:4] == [("HOLD", "between")] * 4 and seen[4] == ("EXIT", "time"); m.go(day(6)); assert "should have been closed" in s.plan()["exits"][0]["reason"]


def test_winners_can_be_held_for_three_days(tmp_path):
    m = Market(path=[.012, .004, .004]); s = service(tmp_path, m, HIGH); s.update(min_hold=3); open_(s); seen = []
    for i in (1, 2, 3): m.go(day(i)); seen.append(s.plan()["exits"][0]["action"])
    assert seen == ["HOLD", "HOLD", "EXIT"]


def test_a_far_spread_is_left_to_expire_and_keeps_the_whole_credit(tmp_path):
    m = Market(path=[.0005] * 10); m.half = .02; s = service(tmp_path, m); s.j.set("x", 1); tid = open_(s); credit = s.j.trade(tid)["entry"]; m.go(date(2026, 6, 12)); x = s.plan()["exits"][0]; assert (x["action"], x["why"]) == ("HOLD", "expire")
    m.go(date(2026, 6, 12), 16, 30); s.plan(); t = s.j.trade(tid); assert t["status"] == "closed" and t["why"] == "expired" and t["pnl"] == pytest.approx(100 * t["contracts"] * credit, abs=.01) and t["closed"] == "2026-06-12"


def test_a_threatened_spread_is_closed_on_its_last_day_or_stopped_before(tmp_path):
    m = Market(path=[-.003] * 9); s = service(tmp_path, m); tid = open_(s); k = s.j.trade(tid)["legs"][0]["strike"]; m.go(date(2026, 6, 12)); m.px[m.days.index(date(2026, 6, 12))] = k * 1.004; s = service(tmp_path, m); x = s.plan()["exits"][0]; assert x["action"] == "EXIT" and x["why"] == "time"
    m = Market(path=[-.035]); s = service(tmp_path / "b", m); open_(s); m.go(day(1)); x = s.plan()["exits"][0]; assert x["action"] == "EXIT" and x["why"] == "stop" and x["share"] <= -2


def test_a_trade_that_expired_while_the_computer_was_off_is_settled_at_that_days_close(tmp_path):
    m = Market(path=[0.] * 8 + [-.08] + [.1] * 6); s = service(tmp_path, m); tid = open_(s); m.go(day(14)); s.plan(); t = s.j.trade(tid); S = m.spot(date(2026, 6, 12)); a, b = (g["strike"] for g in t["legs"]); assert t["status"] == "closed" and t["closed"] == "2026-06-12" and t["pnl"] == pytest.approx(100 * t["contracts"] * (t["entry"] - max(a - S, 0) + max(b - S, 0)), abs=.02) and t["pnl"] < 0


def test_loss_never_exceeds_the_stated_maximum(tmp_path):
    m = Market(path=[-.2]); s = service(tmp_path, m); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"]); m.go(day(1)); s.plan(); s.exit(tid); t = s.j.trade(tid); assert -k["risk_dollars"] - 1 <= t["pnl"] < -.8 * k["risk_dollars"]


def test_missing_quotes_are_estimated_close_to_the_truth():
    """Deep in-the-money legs sometimes have no free quote; parity with the other option must fill the gap."""
    m = Market(); e = date(2026, 6, 26); C = m.chain("SPY", START, lambda l: [e]); k = float(round(C.spot * 1.08)); row = lambda c: C.table[(C.table.k == k) & (C.table.cp == c)].index; t = {"legs": [{"side": -1, "right": -1, "strike": k, "qty": 1, "expiry": e.isoformat()}]}; full = desk.mark(t, C); C.table = C.table.drop(row(-1)); est = desk.mark(t, C); assert not full["estimated"] and est["estimated"] and est["mid"] == pytest.approx(full["mid"], abs=.15); C.table = C.table.drop(row(1)); est = desk.mark(t, C); assert est["estimated"] and est["mid"] == pytest.approx(full["mid"], abs=.6)      # no quote at that strike at all: intrinsic value
    near = {"legs": [{"side": 1, "right": 1, "strike": float(round(C.spot)) + .5, "qty": 1, "expiry": e.isoformat()}]}; assert desk.mark(near, C) is None      # close to the price it cannot be guessed
    k = float(round(C.spot * .9)); C.table = C.table.drop(C.table[C.table.k == k].index); v = desk.mark({"legs": [{"side": 1, "right": -1, "strike": k, "qty": 1, "expiry": e.isoformat()}]}, C); assert v["estimated"] and v["sell"] <= 0      # a far, worthless leg counts as zero


# ---------------------------------------------------------------- by itself

def test_it_trades_once_per_session_at_the_right_time(tmp_path):
    m = Market(path=[.001] * 12); s = service(tmp_path, m, auto=True); m.go(START, 15, 30); s.j.set("auto_done", day(-1).isoformat()); assert not s.auto_tick(); m.go(START, 15, 46); assert s.auto_tick() and len(s.j.trades("builtin", "open")) == 2 and not s.auto_tick()
    for i in range(1, 11): m.go(day(i)); assert s.auto_tick()
    done = s.j.trades("builtin", "closed"); assert len(done) >= 6 and all(1 <= clock.sessions_since(date.fromisoformat(t["opened"]), date.fromisoformat(t["closed"])) <= 9 for t in done) and s.j.trades("builtin", "open")


def test_it_is_on_from_the_start_and_catches_up_until_the_next_open(tmp_path):
    m = Market(path=[.001]); s = Service(tmp_path, source=m, now=lambda: m.now, brain=Scores(LOW)); m.go(day(1), 8, 0); assert s.settings()["auto"] and s.auto_tick(); t = s.j.trades("builtin", "open"); assert len(t) == 2 and all(x["opened"] == START.isoformat() for x in t)      # on the closing quotes of the evening before
    m.go(day(1), 9, 31); assert not s.auto_tick()


def test_the_higher_score_gets_the_money_first(tmp_path):
    s = service(tmp_path, Market(), {"SPY": .6, "QQQ": .9}, auto=True); s.auto_tick(); assert [t["sym"] for t in s.j.trades("builtin", "open")] == ["QQQ", "SPY"]


def test_bad_data_stops_everything_and_it_tries_again(tmp_path):
    m = Market(); s = service(tmp_path, m, auto=True); m.fail = QuoteError("nope")
    with pytest.raises(QuoteError): s.plan()
    assert not s.auto_tick() and "retry" in s.j.notes()[0]["text"] and not s.j.trades("builtin"); m.fail = None; s._retry = 0; assert s.auto_tick() and len(s.j.trades("builtin", "open")) == 2


def test_it_never_trades_on_switched_off_quotes(tmp_path):
    """Yahoo wipes bids and asks at night and sometimes drops out. One ETF without quotes must not hold up the other."""
    m = Market(path=[.001]); s = service(tmp_path, m, auto=True); m.off = {"SPY", "QQQ"}; e = entry(s.plan(force=True)); assert e["action"] == "WAIT" and e["ticket"]["contracts"] >= 1 and not s.auto_tick() and "retry" in s.j.notes()[0]["text"] and not s.j.trades("builtin")
    s._retry, s._chains, m.off = 0, None, {"QQQ"}; assert not s.auto_tick() and [t["sym"] for t in s.j.trades("builtin", "open")] == ["SPY"]; s._retry, s._chains, m.off = 0, None, set(); assert s.auto_tick() and [t["sym"] for t in s.j.trades("builtin", "open")] == ["SPY", "QQQ"]


def test_the_night_is_spent_on_the_closing_quotes(tmp_path):
    m = Market(path=[.001]); s = service(tmp_path, m, auto=True); s.auto_tick(); m.go(START, 16, 30); a = s.plan(force=True); m.off = {"SPY", "QQQ"}; m.half = .3; s._chains = None; b = s.plan(force=True); assert [x["pnl"] for x in a["exits"]] == [x["pnl"] for x in b["exits"]] and a["equity"] == b["equity"] and s.chains()["SPY"].live
    s = service(tmp_path / "new", m, auto=True); assert s.auto_tick() and not s.j.trades("builtin") and "switched off for the night" in s.j.notes()[0]["text"] and entry(s.plan())["action"] == "WAIT"      # started at night: nothing to go by, so the first decision is the next one
    with pytest.raises(ActionError): s.enter(entry(s.plan())["ticket"]["id"] + "x")


def test_wiped_quotes_are_noticed_and_replaced_by_the_last_trades():
    e = date(2026, 6, 26); d = pd.DataFrame({"expiry": e, "days": 25, "k": np.arange(480., 521.), "cp": 1, "bid": 1., "ask": 1.1, "symbol": "X", "last": 1.05, "traded": START}); assert not quotes.blank(d, 500.); d.loc[d.k.between(485, 515), ["bid", "ask"]] = 0.; d.loc[0, "traded"] = day(-1); assert quotes.blank(d, 500.); t = quotes.by_trades(d, START); assert len(t) == 40 and np.allclose(t.mid, 1.05, atol=2e-3) and (t.ask > t.bid).all()


def test_everything_it_does_is_told_in_order(tmp_path):
    m = Market(path=[.03, .03]); s = service(tmp_path, m, HIGH, auto=True); s.auto_tick(); k = [x["kind"] for x in s.feed.items]; assert k[0] == "decision" and k.index("mind") < k.index("plan") < k.index("sending") < k.index("entered") and k.count("entered") == 2; x = s.feed.newest("entered"); assert x["trade"]["contracts"] == x["ticket"]["contracts"] and "odds" in x["ticket"]; m.go(day(1)); s.auto_tick(); assert s.feed.newest("closed")["trade"]["why"] == "target"; json.dumps(plain(list(s.feed.items)), allow_nan=False)


def test_unwatched_it_looks_rarely_and_watched_every_minute(tmp_path, monkeypatch):
    m = Market(); s = service(tmp_path, m); m.go(START, 11, 0); t = [1e6]; monkeypatch.setattr("optedge.live.service.time.monotonic", lambda: t[0]); s.beat(); n = m.asked; t[0] += 120; s.beat(); assert m.asked == n; s.feed.watch(1); s.beat(); assert m.asked == n + 1


def test_many_threads_at_once_do_not_crash(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    s = service(tmp_path, Market())
    with ThreadPoolExecutor(12) as ex: got = list(ex.map(lambda i: s.plan(force=i % 5 == 0)["entries"][0]["action"], range(40)))
    assert set(got) == {"ENTER"}


# ---------------------------------------------------------------- the challenger

def both(s): return s.auto_tick(), s.rival_tick()


def test_the_challenger_decides_after_the_main_account_with_its_own_money(tmp_path):
    m = Market(path=[.001] * 3); s = service(tmp_path, m, auto=True); assert not s.rival_tick() and not s.j.trades("rival") and s.auto_tick() and s.rival_tick() and not s.rival_tick(); a, b = s.j.trades("builtin", "open"), s.j.trades("rival", "open"); assert [t["sym"] for t in b] == ["SPY", "QQQ"] and [(t["legs"], t["contracts"]) for t in a] == [(t["legs"], t["contracts"]) for t in b] and s.j.get("rival_start") == 100_000
    assert [x["kind"] for x in s.feed.items].count("entered") == 2 and s.rival()["equity"] == pytest.approx(s.plan()["equity"]) and desk.used(b)[0] == 0 and s.j.notes(1)[0]["text"].startswith("Challenger: opened")
    with pytest.raises(ActionError): s.exit(b[0]["id"])                                  # it keeps a record, so nobody can interfere


def test_the_needs_of_the_funds_set_its_size_and_the_score_does_not(tmp_path):
    n = {}
    for h in (None, .3, .9): k = entry(service(tmp_path / str(h), Market(), {"SPY": .85, "QQQ": .1}, flow=h and {"hunger": h, "lead": None}).rival())["ticket"]; n[h] = k["contracts"]; one = k["one"]
    assert n == {None: int(1050 / one), .3: int(1050 / one), .9: int(2100 / one)} and entry(service(tmp_path / "x", Market(), {"SPY": .85, "QQQ": .1}, flow={"hunger": .9}).plan())["ticket"]["contracts"] == int(2250 / one)      # the main account does not listen to the funds


def test_a_month_of_bond_trades(tmp_path):
    """June 2026: the call is bought on the 25th and sold on the 30th, the put is bought on the 30th and sold on July 8 (the 3rd is a holiday)."""
    m = Market(path=[.0005] * 27); s = service(tmp_path, m, auto=True, flow={"hunger": .5, "lead": 1.5}); d = START
    while d <= date(2026, 7, 8): m.go(d); both(s); d = clock.add_sessions(d, 1)
    call, put = [t for t in s.j.trades("rival") if t["sym"] == "TLT"]; assert (call["engine"], call["opened"], call["closed"], call["why"]) == ("bondcalls", "2026-06-25", "2026-06-30", "time") and "month ends today" in call["reason"] and (put["engine"], put["opened"], put["closed"]) == ("bondputs", "2026-06-30", "2026-07-08") and abs(call["legs"][0]["delta"] - .65) < .05 and abs(put["legs"][0]["delta"] + .65) < .05
    assert 100 * call["contracts"] * call["maxloss"] <= .06 * 1.6e5 and not [t for t in s.j.trades("builtin") if t["sym"] == "TLT"] and call["score"] is None and {x for x in m.chained[-6:]} >= {"TLT"}


def test_no_bond_put_when_bonds_were_ahead_and_no_bond_quotes_on_other_days(tmp_path):
    m = Market(path=[0.] * 25); s = service(tmp_path, m, flow={"hunger": .5, "lead": -2.}); s.rival(); assert "TLT" not in m.chained; e = entry(s.rival(), "TLT"); assert e["action"] == "NONE" and "Thursday, Jun 25" in e["reason"]; m.go(date(2026, 6, 30)); e = entry(s.rival(), "TLT"); assert e["action"] == "NONE" and "2.0 points behind" in e["reason"]


def test_trouble_with_the_challenger_never_reaches_the_main_account(tmp_path, monkeypatch):
    m = Market(path=[.03]); s = service(tmp_path, m, HIGH, auto=True); real = desk.plan
    def plan(*a, rules=None, **k):
        if rules is RIVAL: raise ZeroDivisionError("oh")
        return real(*a, **k)
    monkeypatch.setattr(desk, "plan", plan); s.beat(); s.beat(); assert len(s.j.trades("builtin", "open")) == 2 and s.feed.newest("plan") and [x["text"] for x in s.j.notes()].count("Challenger: ZeroDivisionError: oh") == 1; s._rest = 0; s.beat(); assert [x["text"] for x in s.j.notes()].count("Challenger: ZeroDivisionError: oh") == 1
    monkeypatch.setattr(desk, "plan", real); s._rest = 0; s.beat(); assert len(s.j.trades("rival", "open")) == 2


def test_missing_bond_quotes_make_only_the_challenger_wait(tmp_path):
    m = Market(path=[0.] * 20); s = service(tmp_path, m, auto=True, flow={"hunger": .5, "lead": 1.}); m.go(date(2026, 6, 25)); m.off = {"TLT"}; assert s.auto_tick() and not s.rival_tick() and {t["sym"] for t in s.j.trades("rival")} == {"SPY", "QQQ"} and not s.plan()["asleep"]; m.off = set(); s._rest = 0; s._chains = None; assert s.rival_tick() and {t["sym"] for t in s.j.trades("rival")} == {"SPY", "QQQ", "TLT"}


def test_the_race_starts_even_and_survives_a_change_of_account(tmp_path):
    m = Market(path=[.001, -.03, .001]); b = FakeAlpaca(m, equity=50_000.); s = service(tmp_path, m, auto=True, broker=b); s.update(account="builtin"); both(s); m.go(day(1)); s.look(); r = s.rival()["race"]; assert r["days"] == ["2026-05-29", "2026-06-01", "2026-06-02"] and r["n"] == 2 and r["main"][0] == r["rival"][0] == 1. and r["main"][-1] == pytest.approx(s.plan()["equity"] / 1e5) and r["rival"][-1] == pytest.approx(r["main"][-1], abs=1e-6) and r["winner"] is None and r["ends"] > "2027-05-01"
    m.go(day(2)); s.look(); now = s.rival()["race"]["now"]["main"]; assert now < .99; s.update(account="alpaca"); s.look(); assert s.rival()["race"]["now"]["main"] == pytest.approx(now); b.eq = 55_000.; s.look(); assert s.rival()["race"]["now"]["main"] == pytest.approx(1.1 * now) and s.rival()["race"]["now"]["rival"] < .99


def test_after_250_days_the_better_one_for_its_risk_wins(tmp_path):
    s = service(tmp_path, Market()); s.rival(); r = np.random.default_rng(2).normal(0, .01, 250); D = [day(-250 + i).isoformat() for i in range(250)]
    for i, d in enumerate(D): s.j.save_equity("race", d, float(np.prod(1 + r[: i + 1] + .0005))); s.j.save_equity("rival", d, float(1e5 * np.prod(1 + r[: i + 1] + .001)))
    x = s.race(1e5, START.isoformat()); assert x["n"] == 251 and len(x["main"]) == len(x["days"]) == 252 and x["winner"] == "rival" and x["sharpe"]["rival"] > x["sharpe"]["main"] > 0


def test_starting_over_restarts_the_race_and_an_old_journal_just_joins_it(tmp_path):
    m = Market(path=[.001]); s = service(tmp_path, m, auto=True); both(s); s.reset_builtin(30_000); assert not s.j.trades("rival") and s.j.get("race") is None and s.rival()["start"] == 30_000 and s.j.get("race")["base"] == 30_000
    s = service(tmp_path / "old", m, auto=True); s.auto_tick(); n = len(s.j.trades("builtin", "open"))
    for k in ("race", "rival_start"): s.j.set(k, None)                                   # what a journal looks like that was written before there was a challenger
    m.go(day(1)); s2 = Service(tmp_path / "old", source=m, now=lambda: m.now, brain=Scores(LOW)); p = s2.plan(); assert len(p["exits"]) == n and s2.j.get("rival_start") == pytest.approx(p["equity"]) and s2.rival()["race"]["now"] == {"main": 1., "rival": 1.}


# ---------------------------------------------------------------- Alpaca

@pytest.mark.parametrize("say,legs", [(HIGH, 1), (LOW, 2)])
def test_alpaca_cycle(tmp_path, say, legs):
    m = Market(path=[.03] if legs == 1 else [-.035]); b = FakeAlpaca(m, fill_at=.5); s = service(tmp_path, m, say, b); k = entry(s.plan())["ticket"]; assert len(k["legs"]) == legs; tid = s.enter(k["id"], wait=True); t = s.j.trade(tid); assert t["status"] == "open" and k["mid"] - .011 <= t["net"] <= k["worst"] + .011
    m.go(day(1)); x = s.plan()["exits"][0]; assert x["action"] == "EXIT"; s.exit(tid, wait=True, reason=x["reason"], why=x["why"]); t = s.j.trade(tid); assert t["status"] == "closed" and not b.held() and b.sent[-1]["closing"] and (b.sent[-1]["limit"] < 0) == (legs == 1)


def test_alpaca_decision_without_any_click(tmp_path):
    m = Market(path=[.0]); b = FakeAlpaca(m); s = service(tmp_path, m, LOW, b, auto=True); assert s.auto_tick() and len(s.j.trades("alpaca", "open")) == 2 and len(b.held()) == 4; m.go(START, 18, 0); s.j.set("auto_done", None); assert not s.auto_tick()      # no catching up after the close with a real broker


def test_alpaca_partial_close_keeps_the_rest(tmp_path):
    m = Market(path=[.0]); b = FakeAlpaca(m); s = service(tmp_path, m, LOW, b); tid = open_(s, n=8, wait=True); m.go(day(1)); s.plan(); b.portion = .25; s.exit(tid, wait=True); a, r = s.j.trade(tid), s.j.trades("alpaca", "open"); assert a["status"] == "closed" and len(r) == 1 and a["contracts"] + r[0]["contracts"] == 8 and r[0]["opened"] == a["opened"] and -b.pos[r[0]["legs"][0]["symbol"]] == r[0]["contracts"]


def test_alpaca_refusals_leave_no_trade(tmp_path):
    m = Market(); s = service(tmp_path, m, LOW, FakeAlpaca(m, reject="insufficient buying power")); tid = open_(s, wait=True); assert s.j.trade(tid)["status"] == "void" and "insufficient" in s.j.notes()[0]["text"]
    s = service(tmp_path / "b", m, LOW, FakeAlpaca(m, level=2))
    with pytest.raises(ActionError, match="level 3"): open_(s, wait=True)
    s = service(tmp_path / "c", m, HIGH, FakeAlpaca(m, level=2)); assert s.j.trade(open_(s, wait=True))["status"] == "open"      # buying a call only needs level 2
    s = service(tmp_path / "d", m, LOW, FakeAlpaca(m)); k = entry(s.plan())["ticket"]; m.go(START, 18, 0)
    with pytest.raises(ActionError, match="market is closed"): s.enter(k["id"], wait=True)


def test_alpaca_trade_closed_elsewhere_is_noticed(tmp_path):
    m = Market(path=[.0]); b = FakeAlpaca(m); s = service(tmp_path, m, LOW, b); tid = open_(s, wait=True); b.pos.clear(); m.go(day(1)); s.plan(); t = s.j.trade(tid); assert t["status"] == "closed" and "outside" in t["reason"]


def test_restart_during_an_order_recovers(tmp_path):
    m = Market(); b = FakeAlpaca(m); s = service(tmp_path, m, LOW, b); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], wait=True); s.j.update_trade(tid, status="opening", opened_at="2026-05-01T10:00:00-04:00", contracts=99); s.plan(); t = s.j.trade(tid); assert t["status"] == "open" and t["contracts"] == k["contracts"]


def test_disconnect_deletes_the_keys(tmp_path):
    m = Market(); s = service(tmp_path, m, LOW, FakeAlpaca(m)); assert s.keyfile.exists(); s.disconnect(); assert not s.keyfile.exists() and s.account == "builtin"
