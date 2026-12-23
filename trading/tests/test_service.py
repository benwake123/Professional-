"""Whole trade cycles on a made-up market: what gets opened, when it is closed, and whether the money adds up."""
from datetime import date

import pytest

from optedge.live import clock, signals
from optedge.live.quotes import QuoteError
from optedge.live.service import ActionError, Service
from tests.fakes import FakeAlpaca, Market

DAY = date(2026, 6, 1)


def service(tmp_path, m, broker=None, **kw):
    s = Service(tmp_path, source=m, make_broker=lambda k, x: broker, now=lambda: m.now, waits=(0, 0, 0), **kw)
    if broker: s.connect("K", "S")
    return s


def entry(p, sym="SPY"): return next(e for e in p["entries"] if e["sym"] == sym)


def day(n): return clock.add_sessions(DAY, n)


def test_calm_uptrend_opens_one_half_size_trade_and_no_second(tmp_path):
    m = Market(path=[.001] * 8); s = service(tmp_path, m); p = s.plan(); e = entry(p); k = e["ticket"]
    assert e["state"] == "up" and e["action"] == "ENTER" and [(g["side"], g["right"]) for g in k["legs"]] == [(1, 1), (-1, -1), (1, -1)] and 11 <= k["dte"] <= 20
    assert abs(k["risk_dollars"] - .02 * 100_000) <= .5 * k["one_contract"] + 1 and k["legs"][0]["strike"] > k["spot"] > k["legs"][1]["strike"] > k["legs"][2]["strike"]
    s.enter(k["id"]); assert entry(s.plan())["action"] == "DONE"
    m.go(day(1)); e = entry(s.plan()); assert e["action"] == "NONE" and "already open" in e["reason"]


def test_built_in_profit_adds_up(tmp_path):
    m = Market(path=[.01] * 6); s = service(tmp_path, m); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"]); t = s.j.trade(tid); n = k["contracts"]
    now = s.equity(s.data()[1]) - 100_000; spread = sum(g["ask"] - g["bid"] for g in k["legs"]); assert now == pytest.approx(-100 * n * (spread + 2 * 3 * .0005), abs=.02)     # opening costs exactly one round trip of spread and fees
    m.go(day(5)); p = s.plan(force=True); x = p["exits"][0]; assert x["action"] == "EXIT" and x["day"] == 5 and x["pnl"] > 0
    s.exit(tid); t = s.j.trade(tid); assert t["status"] == "closed" and t["pnl"] == pytest.approx(x["pnl"], abs=.02) and t["pnl"] <= 100 * n * 1e3 and s.equity(s.data()[1]) == pytest.approx(100_000 + t["pnl"], abs=.02)
    s2 = Service(tmp_path, source=m, now=lambda: m.now); assert s2.j.trade(tid)["pnl"] == t["pnl"]                                                                               # still there after a restart


def test_loss_never_exceeds_the_stated_maximum(tmp_path):
    m = Market(path=[-.09, -.06, -.03, 0, 0], vix=[45] * 5); s = service(tmp_path, m); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"]); m.go(day(5)); s.plan(force=True); s.exit(tid); t = s.j.trade(tid)
    assert -k["risk_dollars"] * 1.05 <= t["pnl"] < -.7 * k["risk_dollars"]


def test_dip_and_panic_use_five_shared_slots(tmp_path):
    m = Market(path=[-.035, -.001, -.001, -.001, -.001, -.001, -.001, -.001], vix=[24, 24, 24, 24, 24, 24, 24, 24]); s = service(tmp_path, m); seen = []
    for i in range(1, 8):
        m.go(day(i)); p = s.plan(); e = entry(p); seen.append((e["state"], e["action"]))
        for x in p["exits"]:
            if x["action"] == "EXIT": s.exit(x["trade"]["id"])
        e = entry(s.plan())
        if e["action"] == "ENTER": s.enter(e["ticket"]["id"])
        assert len([t for t in s.j.trades("builtin", "open") if t["sym"] == "SPY"]) <= 5
    states = [a for a, _ in seen]; assert states[:5] == ["panic"] * 5 and states[5] == "stale"                     # the sixth stress day in a row is no longer fresh
    assert entry(s.plan())["state"] in ("panic", "stale") and all(b in ("ENTER", "NONE", "DONE") for _, b in seen)


def test_dip_sells_a_put_spread(tmp_path):
    m = Market(path=[-.012, -.012, -.012], vix=[18, 18, 18]); s = service(tmp_path, m); m.go(day(3)); e = entry(s.plan()); assert e["state"] == "dip"; k = e["ticket"]
    assert [(g["side"], g["right"]) for g in k["legs"]] == [(-1, -1), (1, -1)] and k["mid"] < 0 and k["maxgain"] == pytest.approx(-k["worst"] - .001) and .55 < k["p_profit"] < .95


def test_downtrend_stays_out(tmp_path):
    s = service(tmp_path, Market(up=False)); p = s.plan(); assert all(e["action"] == "NONE" and e["state"] == "down" for e in p["entries"])


def test_small_account_is_told_what_it_needs(tmp_path):
    s = service(tmp_path, Market()); s.update(start=5_000); e = entry(s.plan()); assert e["action"] == "TOO_SMALL" and "needs about $" in e["reason"]


def test_changed_ticket_and_wrong_sign_are_refused(tmp_path):
    m = Market(path=[.03]); s = service(tmp_path, m); k = entry(s.plan())["ticket"]
    with pytest.raises(ActionError, match="far from the current market"): s.enter(k["id"], price=50.)
    m.go(day(1))
    with pytest.raises(ActionError, match="Prices moved"): s.enter(k["id"])


def test_own_fill_price_and_removal(tmp_path):
    s = service(tmp_path, Market()); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], contracts=2, price=k["mid"] - .05); t = s.j.trade(tid); assert t["contracts"] == 2 and t["entry"] == pytest.approx(-(k["mid"] - .05) - .0015)
    s.void(tid); assert s.equity(s.data()[1]) == 100_000 and entry(s.plan())["action"] == "ENTER"


def test_crash_brake_halves_new_trades_only_when_switched_on(tmp_path):
    s = service(tmp_path, Market()); s.update(start=300_000); s.j.save_equity("builtin", "2026-05-01", 360_000.0); p = s.plan(); k = entry(p)["ticket"]; assert not p["braking"] and k["size"] == .5
    s.update(brake=True); q = s.plan(); b = entry(q)["ticket"]; assert q["braking"] and b["size"] == .25 and b["want"] == pytest.approx(k["want"] / 2) and b["contracts"] < k["contracts"] and "17% below" in q["warnings"][-1] and p["warnings"] == [w for w in q["warnings"] if "brake" not in w]
    s.reset_builtin(300_000); assert not s.plan()["braking"]                                                       # a restarted account has no old peak


def test_bad_data_stops_everything(tmp_path):
    m = Market(); s = service(tmp_path, m); m.fail = QuoteError("nope")
    with pytest.raises(QuoteError): s.plan()


# ---------------------------------------------------------------- automation

def test_automatic_trading_runs_once_per_session_at_the_right_time(tmp_path):
    m = Market(path=[.002] * 12); s = service(tmp_path, m); s.update(auto=True); m.go(DAY, 15, 30); assert not s.auto_tick(); m.go(DAY, 15, 46); assert s.auto_tick(); assert len(s.j.trades("builtin", "open")) == 2 and not s.auto_tick()
    for i in range(1, 11): m.go(day(i)); s.auto_tick()
    done = s.j.trades("builtin", "closed"); assert len(done) == 4 and all(3 <= clock.sessions_since(date.fromisoformat(t["opened"]), date.fromisoformat(t["closed"])) <= 5 for t in done) and len(s.j.trades("builtin", "open")) == 2


def test_automatic_catch_up_after_the_close_only_the_same_day(tmp_path):
    m = Market(path=[.001]); s = service(tmp_path, m); s.update(auto=True); m.go(DAY, 21, 0); assert s.auto_tick() and len(s.j.trades("builtin", "open")) == 2
    m2 = Market(path=[.001]); s2 = service(tmp_path / "b", m2); s2.update(auto=True); m2.go(day(1), 8, 0); assert not s2.auto_tick()


# ---------------------------------------------------------------- Alpaca

def test_alpaca_cycle(tmp_path):
    m = Market(path=[.004] * 6); b = FakeAlpaca(m, fill_at=.5); s = service(tmp_path, m, b); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], wait=True); t = s.j.trade(tid); assert t["status"] == "open" and k["mid"] - .02 <= t["net"] <= k["worst"] + .01 and len(b.sent) == 2
    m.go(day(5)); x = s.plan()["exits"][0]; assert x["action"] == "EXIT"; s.exit(tid, wait=True); t = s.j.trade(tid); assert t["status"] == "closed" and not any(b.pos.values()) and b.sent[-1]["closing"]


def test_alpaca_partial_close_keeps_the_rest(tmp_path):
    m = Market(path=[.004] * 6); b = FakeAlpaca(m); s = service(tmp_path, m, b); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], contracts=8, wait=True); m.go(day(5)); s.plan(); b.portion = .25; s.exit(tid, wait=True)
    a, r = s.j.trade(tid), s.j.trades("alpaca", "open"); assert a["status"] == "closed" and len(r) == 1 and a["contracts"] + r[0]["contracts"] == 8 and r[0]["opened"] == a["opened"] and b.pos[r[0]["legs"][0]["symbol"]] == r[0]["contracts"]


def test_alpaca_refusals_leave_no_trade(tmp_path):
    m = Market(); s = service(tmp_path, m, FakeAlpaca(m, reject="insufficient buying power")); tid = s.enter(entry(s.plan())["ticket"]["id"], wait=True); assert s.j.trade(tid)["status"] == "void" and "insufficient" in s.j.notes()[0]["text"]
    m = Market(); s = service(tmp_path / "b", m, FakeAlpaca(m, level=2)); 
    with pytest.raises(ActionError, match="level 3"): s.enter(entry(s.plan())["ticket"]["id"], wait=True)
    m = Market(); s = service(tmp_path / "c", m, FakeAlpaca(m)); k = entry(s.plan())["ticket"]; m.go(DAY, 18, 0)
    with pytest.raises(ActionError, match="market is closed"): s.enter(k["id"], wait=True)


def test_alpaca_trade_closed_elsewhere_is_noticed(tmp_path):
    m = Market(path=[.001] * 3); b = FakeAlpaca(m); s = service(tmp_path, m, b); tid = s.enter(entry(s.plan())["ticket"]["id"], wait=True); b.pos.clear(); m.go(day(1)); s.plan(); t = s.j.trade(tid); assert t["status"] == "closed" and "outside" in t["reason"]


def test_restart_during_an_order_recovers(tmp_path):
    m = Market(path=[.001] * 3); b = FakeAlpaca(m); s = service(tmp_path, m, b); k = entry(s.plan())["ticket"]; tid = s.enter(k["id"], wait=True); s.j.update_trade(tid, status="opening", opened_at="2026-05-01T10:00:00-04:00", contracts=9)
    s.plan(); t = s.j.trade(tid); assert t["status"] == "open" and t["contracts"] == k["contracts"]


def test_disconnect_deletes_the_keys(tmp_path):
    m = Market(); s = service(tmp_path, m, FakeAlpaca(m)); assert s.keyfile.exists(); s.disconnect(); assert not s.keyfile.exists() and s.account == "builtin"


def test_many_threads_at_once_do_not_crash(tmp_path):
    """The dashboard answers requests in parallel; the numerical code must never run twice at the same time."""
    from concurrent.futures import ThreadPoolExecutor
    s = service(tmp_path, Market())
    with ThreadPoolExecutor(12) as ex: got = list(ex.map(lambda i: s.plan(force=i % 5 == 0)["entries"][0]["action"], range(48)))
    assert set(got) == {"ENTER"}


def test_missing_quote_is_estimated_close_to_the_truth():
    """Deep in-the-money legs sometimes have no free quote; parity with the other option must fill the gap."""
    m = Market(); d = m.yahoo_chain("SPY", DAY); S = d.spot; e = next(x for x in d.table.expiry.unique() if (x - DAY).days == 18 or 11 <= (x - DAY).days <= 20); k = float(2 * round(S * 1.08 / 2)); row = lambda c: d.table[(d.table.expiry == e) & (d.table.k == k) & (d.table.cp == c)]
    t = {"legs": [{"side": -1, "right": -1, "strike": k, "qty": 1, "expiry": e.isoformat()}]}; full = signals.mark(t, d); d.table = d.table.drop(row(-1).index); est = signals.mark(t, d); assert not full["estimated"] and est["estimated"] and est["mid"] == pytest.approx(full["mid"], abs=.15)
    d.table = d.table.drop(row(1).index); assert signals.mark(t, d) is None
