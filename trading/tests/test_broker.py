"""What is sent to Alpaca, checked field by field against its documented format, and how orders are worked."""
import json
import stat

import pytest

import requests

from optedge.live.broker import PAPER, AlpacaPaper, BrokerError, Fill, Unreachable, load_keys, save_keys, tally, work

LEGS = [{"side": 1, "right": 1, "strike": 745., "qty": 1, "symbol": "SPY270108C00745000"}, {"side": -1, "right": -1, "strike": 720., "qty": 1, "symbol": "SPY270108P00720000"}, {"side": 1, "right": -1, "strike": 692., "qty": 1, "symbol": "SPY270108P00692000"}]


class Reply:
    def __init__(self, code=200, body=None): self.status_code, self.body, self.content = code, body, b"x" if body is not None else b""
    def json(self): return self.body


class Http:
    def __init__(self, *replies): self.replies, self.calls = list(replies), []
    def request(self, method, url, **kw):
        self.calls.append((method, url, kw)); r = self.replies.pop(0)
        if isinstance(r, Exception): raise r
        return r


def test_open_order_matches_the_documented_format():
    h = Http(Reply(200, {"id": "abc"})); assert AlpacaPaper("K", "S", h).submit(LEGS, 2, .46, False, "tag") == "abc"
    m, url, kw = h.calls[0]; assert (m, url) == ("POST", f"{PAPER}/v2/orders") and kw["headers"] == {"APCA-API-KEY-ID": "K", "APCA-API-SECRET-KEY": "S"}
    assert kw["json"] == {"order_class": "mleg", "qty": "2", "type": "limit", "limit_price": "0.46", "time_in_force": "day", "client_order_id": "tag", "legs": [
        {"symbol": "SPY270108C00745000", "ratio_qty": "1", "side": "buy", "position_intent": "buy_to_open"}, {"symbol": "SPY270108P00720000", "ratio_qty": "1", "side": "sell", "position_intent": "sell_to_open"}, {"symbol": "SPY270108P00692000", "ratio_qty": "1", "side": "buy", "position_intent": "buy_to_open"}]}


def test_close_order_reverses_every_leg_and_a_credit_is_negative():
    h = Http(Reply(200, {"id": "abc"})); AlpacaPaper("K", "S", h).submit(LEGS, 1, -1.2, True, "t"); b = h.calls[0][2]["json"]
    assert b["limit_price"] == "-1.20" and [g["position_intent"] for g in b["legs"]] == ["sell_to_close", "buy_to_close", "sell_to_close"] and [g["side"] for g in b["legs"]] == ["sell", "buy", "sell"]


def test_a_single_call_is_an_ordinary_order_with_a_positive_limit():
    h = Http(Reply(200, {"id": "a"}), Reply(200, {"id": "b"})); b = AlpacaPaper("K", "S", h); b.submit(LEGS[:1], 9, 2.38, False, "t1"); b.submit(LEGS[:1], 9, -3.61, True, "t2"); buy, sell = h.calls[0][2]["json"], h.calls[1][2]["json"]
    assert buy == {"symbol": "SPY270108C00745000", "qty": "9", "side": "buy", "type": "limit", "limit_price": "2.38", "time_in_force": "day", "position_intent": "buy_to_open", "client_order_id": "t1"} and sell == {**buy, "side": "sell", "limit_price": "3.61", "position_intent": "sell_to_close", "client_order_id": "t2"}


def test_selling_a_single_call_brings_money_in():
    o = lambda side: AlpacaPaper("K", "S", Http(Reply(200, {"id": "1", "status": "filled", "filled_qty": "9", "filled_avg_price": "3.60", "side": side}))).order("1")["price"]; assert o("buy") == 3.60 and o("sell") == -3.60


def test_fill_price_comes_from_the_legs_with_the_right_sign():
    legs = [{"side": "buy", "ratio_qty": "1", "filled_avg_price": "2.70"}, {"side": "sell", "ratio_qty": "1", "filled_avg_price": "5.50"}, {"side": "buy", "ratio_qty": "1", "filled_avg_price": "1.50"}]
    h = Http(Reply(200, {"id": "1", "status": "filled", "filled_qty": "3", "filled_avg_price": "1.30", "legs": legs})); o = AlpacaPaper("K", "S", h).order("1"); assert o["filled"] == 3 and o["price"] == pytest.approx(-1.30) and h.calls[0][2]["params"] == {"nested": "true"}


def test_only_the_paper_address_exists_in_the_code():
    import pathlib
    from optedge.live import broker
    text = "".join(p.read_text() for p in pathlib.Path(broker.__file__).parents[1].rglob("*.py")); assert "//api.alpaca.markets" not in text and "paper-api.alpaca.markets" in text


def test_errors_are_readable():
    with pytest.raises(BrokerError, match="PAPER account"): AlpacaPaper("K", "S", Http(Reply(401, {"message": "unauthorized"}))).account()
    with pytest.raises(BrokerError, match="insufficient options buying power"): AlpacaPaper("K", "S", Http(Reply(403, {"message": "insufficient options buying power"}))).submit(LEGS, 1, 1, False, "x")


def test_a_question_is_repeated_but_an_order_is_not():
    gone, up = requests.ConnectionError(), Reply(200, {"id": "7", "status": "new"}); naps = []; h = Http(gone, Reply(502), up); assert AlpacaPaper("K", "S", h, naps.append).order("7")["status"] == "new" and naps == [1, 3]
    with pytest.raises(Unreachable, match="ConnectionError"): AlpacaPaper("K", "S", Http(gone, gone, gone), naps.append).positions()
    h = Http(gone)
    with pytest.raises(Unreachable): AlpacaPaper("K", "S", h, naps.append).submit(LEGS, 1, 1, False, "x")
    assert len(h.calls) == 1


def test_an_order_is_found_under_its_name():
    h = Http(Reply(200, {"id": "abc"}), Reply(200, {"id": "abc", "status": "filled", "filled_qty": "2", "filled_avg_price": "1.10", "side": "buy"})); o = AlpacaPaper("K", "S", h).find("oe7o1-0"); assert o["filled"] == 2 and h.calls[0][1] == f"{PAPER}/v2/orders:by_client_order_id" and h.calls[0][2]["params"] == {"client_order_id": "oe7o1-0"}
    assert AlpacaPaper("K", "S", Http(Reply(404, {"message": "order not found"}))).find("nope") is None
    with pytest.raises(BrokerError): AlpacaPaper("K", "S", Http(Reply(403, {"message": "forbidden"}))).find("x")


def test_etf_prices_now_and_a_while_ago():
    from datetime import datetime; from zoneinfo import ZoneInfo
    h = Http(Reply(200, {"trade": {"p": 738.5}}), Reply(200, {"trades": [{"p": 737.9}]}), Reply(200, {"trades": None})); b = AlpacaPaper("K", "S", h); t = datetime(2026, 12, 24, 12, 30, tzinfo=ZoneInfo("America/New_York")); assert b.price("SPY") == 738.5 and b.price("SPY", t) == 737.9 and h.calls[1][2]["params"] == {"feed": "iex", "start": "2026-12-24T17:25:00Z", "end": "2026-12-24T17:30:00Z", "sort": "desc", "limit": 1}
    with pytest.raises(BrokerError, match="No SPY trade"): b.price("SPY", t)


def test_what_was_paid_for_something_closed_at_alpaca():
    from datetime import datetime, timezone
    A = [{"symbol": "X", "side": "sell", "price": "0.23", "qty": "1"}, {"symbol": "X", "side": "buy", "price": "0.66", "qty": "3"}, {"symbol": "Y", "side": "buy", "price": "9", "qty": "9"}, {"symbol": "X", "side": "buy", "price": "0.60", "qty": "5"}, {"symbol": "X", "side": "sell_short", "price": "0.64", "qty": "8"}]; t = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc); f = lambda side, n: AlpacaPaper("K", "S", Http(Reply(200, A))).paid("X", side, n, t)
    assert f(1, 3) == pytest.approx(.66) and f(1, 4) == pytest.approx((3 * .66 + .60) / 4) and f(1, 9) is None and f(-1, 1) == pytest.approx(.23)


def test_positions_know_what_was_sold():
    assert AlpacaPaper("K", "S", Http(Reply(200, [{"symbol": "A", "qty": "4", "side": "long"}, {"symbol": "B", "qty": "-4", "side": "short"}]))).positions() == {"A": 4, "B": -4}


def test_keys_are_private_and_survive_a_round_trip(tmp_path):
    p = tmp_path / "secrets" / "alpaca.json"; save_keys(p, "K", "S"); assert load_keys(p) == ("K", "S") and stat.S_IMODE(p.stat().st_mode) == 0o600 and stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    p.write_text("not json"); assert load_keys(p) is None


class Tape:
    """Fake broker driven by a script: each order is filled when its limit is at least `need[i]`; `part` contracts at a time."""
    def __init__(self, need, part=99): self.need, self.part, self.o, self.sent = need, part, {}, []
    def quotes(self, s): return {"SPY270108C00745000": (2.6, 2.8), "SPY270108P00720000": (5.4, 5.6), "SPY270108P00692000": (1.4, 1.6)}
    def submit(self, legs, n, px, closing, cid):
        assert all(o["status"] != "new" for o in self.o.values()); i = len(self.sent); self.sent.append((n, px)); k = min(n, self.part) if px >= self.need - 1e-9 else 0; self.o[str(i)] = {"status": "filled" if k == n else "new", "filled": k, "price": px if k else None}; return str(i)
    def order(self, i): return dict(self.o[i])
    def cancel(self, i): self.o[i]["status"] = "canceled"
    def find(self, name): i = name.rsplit("-", 1)[1]; return self.order(i) | {"id": i} if i in self.o else None


def fast(b, n=4, closing=False, legs=LEGS, **kw):
    t = [0.]
    def sleep(s): t[0] += s
    return work(b, legs, n, closing, "t", sleep=sleep, clock=lambda: t[0], **kw)


def test_starts_at_the_middle_then_takes_the_worst_price_then_a_little_more():
    b = Tape(need=-.8); f = fast(b); assert [p for _, p in b.sent] == [-1.3, -1.0, -.5] and f == Fill(4, -.5)               # mid = 2.7-5.5+1.5, worst = 2.8-5.4+1.6, and 2 cents plus 5% of 2.7+5.5+1.5
    b = Tape(need=-1.0); assert fast(b) == Fill(4, -1.0) and len(b.sent) == 2
    b = Tape(need=-1.3); assert fast(b) == Fill(4, -1.3) and len(b.sent) == 1
    assert fast(Tape(need=5.)) is None


def test_partial_fills_are_added_up_and_only_the_rest_is_resent():
    b = Tape(need=-1.3, part=2); f = fast(b, 5); assert [n for n, _ in b.sent] == [5, 3, 1] and f.contracts == 5 and f.net_debit == pytest.approx((2 * -1.3 + 2 * -1.0 + 1 * -.5) / 5)


def test_exit_goes_a_little_past_the_quotes_on_the_last_try():
    b = Tape(need=1.7); f = fast(b, 1, True); assert [p for _, p in b.sent] == [1.3, 1.6, 2.62] and f.contracts == 1            # 5 cents plus 10%: a trade that has to end gives way further


def test_a_spread_that_should_bring_in_money_never_costs_any():
    class Thin(Tape):
        def quotes(self, s): return {"SPY270108P00720000": (.20, .30), "SPY270108P00692000": (.10, .18)}
    b = Thin(need=9); assert fast(b, legs=LEGS[1:]) is None and [p for _, p in b.sent] == [-.11, -.03, -.03]


def test_nothing_is_sent_once_the_market_is_closed():
    b = Tape(need=-1.0); assert fast(b, still=lambda: False) is None and not b.sent; left = [True, False]; b = Tape(need=9); assert fast(b, still=lambda: left.pop(0)) is None and len(b.sent) == 1


class Bad(Tape):
    """The connection breaks on the way to Alpaca (`lost`) or on the way back (`mute`), and stays away for the next `away` questions."""
    lost = mute = False; away = 0
    def _up(self):
        if self.away: self.away -= 1; raise Unreachable("Could not reach Alpaca (Test).")
    def quotes(self, s): self._up(); return super().quotes(s)
    def order(self, i): self._up(); return super().order(i)
    def find(self, name): self._up(); return super().find(name)
    def submit(self, *a):
        if self.lost: self.lost = False; raise Unreachable("lost")
        i = super().submit(*a)
        if self.mute: self.mute = False; raise Unreachable("mute")
        return i


def test_an_order_whose_answer_got_lost_is_looked_up_and_never_doubled():
    b = Bad(need=-1.3); b.mute = True; assert fast(b) == Fill(4, -1.3) and len(b.sent) == 1                                  # it had arrived
    b = Bad(need=-1.3); b.lost = True; assert fast(b) == Fill(4, -1.3) and len(b.sent) == 1                                  # it had not, so it is sent once more
    b = Bad(need=-1.3); b.mute, b.away = True, 0
    def find(name): raise Unreachable("still away")
    b.find = find
    with pytest.raises(Unreachable): fast(b)
    del b.find; assert tally(b, "t") == Fill(4, -1.3) and len(b.sent) == 1


def test_what_an_interrupted_order_left_behind_is_ended_and_added_up():
    b = Tape(need=-1.0, part=2); b.submit(LEGS, 5, -1.3, False, "t-0"); b.cancel("0"); b.submit(LEGS, 5, -1.0, False, "t-1"); assert b.o["1"]["status"] == "new"; assert tally(b, "t") == Fill(2, -1.0) and b.o["1"]["status"] == "canceled"
    assert tally(Tape(need=0), "t") is None


def test_never_sends_a_limit_of_exactly_zero():
    class Z(Tape):
        def quotes(self, s): return {"SPY270108C00745000": (3.9, 4.1), "SPY270108P00720000": (5.4, 5.6), "SPY270108P00692000": (1.4, 1.6)}
    b = Z(need=.01); fast(b, 1); assert b.sent[0][1] == .01


def test_a_single_call_is_bought_and_sold_even_if_the_quotes_are_off():
    b = Tape(need=2.8 * 1.04); assert fast(b, legs=LEGS[:1]) == Fill(4, 2.95) and [p for _, p in b.sent] == [2.7, 2.8, 2.95]
    b = Tape(need=-2.6 * .94); assert fast(b, closing=True, legs=LEGS[:1]) == Fill(4, -2.28) and [p for _, p in b.sent] == [-2.7, -2.6, -2.28]
    b = Tape(need=3.4); assert fast(b, legs=LEGS[:1], quotes=lambda: {LEGS[0]["symbol"]: (3.3, 3.5)}) == Fill(4, 3.4) and len(b.sent) == 1      # quotes from elsewhere
    class Dust(Tape):
        def quotes(self, s): return {"SPY270108C00745000": (0., .01)}
    b = Dust(need=9); fast(b, closing=True, legs=LEGS[:1]); assert all(p <= -.01 for _, p in b.sent)      # never a limit of zero, never paying to sell


def test_never_pays_more_than_the_width_to_leave_a_spread():
    class Wild(Tape):
        def quotes(self, s): return {"SPY270108P00720000": (19., 24.), "SPY270108P00692000": (.1, 5.)}
    b = Wild(need=99); fast(b, 1, True, legs=[{**LEGS[1], "strike": 700.}, LEGS[2]]); assert [p for _, p in b.sent][-1] == 8.      # 700 - 692
