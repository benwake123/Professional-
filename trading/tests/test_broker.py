"""What is sent to Alpaca, checked field by field against its documented format, and how orders are worked."""
import json
import stat

import pytest

from optedge.live.broker import PAPER, AlpacaPaper, BrokerError, Fill, load_keys, save_keys, work

LEGS = [{"side": 1, "right": 1, "strike": 745., "qty": 1, "symbol": "SPY270108C00745000"}, {"side": -1, "right": -1, "strike": 720., "qty": 1, "symbol": "SPY270108P00720000"}, {"side": 1, "right": -1, "strike": 692., "qty": 1, "symbol": "SPY270108P00692000"}]


class Reply:
    def __init__(self, code=200, body=None): self.status_code, self.body, self.content = code, body, b"x" if body is not None else b""
    def json(self): return self.body


class Http:
    def __init__(self, *replies): self.replies, self.calls = list(replies), []
    def request(self, method, url, **kw): self.calls.append((method, url, kw)); return self.replies.pop(0)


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


def fast(b, n=4, closing=False, legs=LEGS, **kw):
    t = [0.]
    def sleep(s): t[0] += s
    return work(b, legs, n, closing, "t", sleep=sleep, clock=lambda: t[0], **kw)


def test_starts_at_the_middle_and_walks_to_the_worst_price():
    b = Tape(need=-1.0); f = fast(b); assert [p for _, p in b.sent] == [-1.3, -1.15, -1.0] and f == Fill(4, -1.0)            # mid = 2.7-5.5+1.5, worst = 2.8-5.4+1.6
    b = Tape(need=-1.3); assert fast(b) == Fill(4, -1.3) and len(b.sent) == 1
    assert fast(Tape(need=5.)) is None


def test_partial_fills_are_added_up_and_only_the_rest_is_resent():
    b = Tape(need=-1.3, part=2); f = fast(b, 5); assert [n for n, _ in b.sent] == [5, 3, 1] and f.contracts == 5 and f.net_debit == pytest.approx((2 * -1.3 + 2 * -1.15 + 1 * -1.0) / 5)


def test_exit_goes_a_little_past_the_quotes_on_the_last_try():
    b = Tape(need=1.55); f = fast(b, 1, True); assert b.sent[0][1] == 1.3 and b.sent[-1][1] == pytest.approx(1.65) and f.contracts == 1


def test_never_sends_a_limit_of_exactly_zero():
    class Z(Tape):
        def quotes(self, s): return {"SPY270108C00745000": (3.9, 4.1), "SPY270108P00720000": (5.4, 5.6), "SPY270108P00692000": (1.4, 1.6)}
    b = Z(need=.01); fast(b, 1); assert b.sent[0][1] == .01


def test_a_single_call_is_bought_and_sold_from_the_middle_to_the_worst_price():
    b = Tape(need=2.8); assert fast(b, legs=LEGS[:1]) == Fill(4, 2.8) and [p for _, p in b.sent] == [2.7, 2.75, 2.8]
    b = Tape(need=-2.6); assert fast(b, closing=True, legs=LEGS[:1]) == Fill(4, pytest.approx(-2.57)) and [p for _, p in b.sent] == [-2.7, -2.65, -2.57]      # the last try goes a little past the bid
    class Dust(Tape):
        def quotes(self, s): return {"SPY270108C00745000": (0., .01)}
    b = Dust(need=9); fast(b, closing=True, legs=LEGS[:1]); assert all(p <= -.01 for _, p in b.sent)      # never a limit of zero, never paying to sell


def test_never_pays_more_than_the_width_to_leave_a_spread():
    class Wild(Tape):
        def quotes(self, s): return {"SPY270108P00720000": (19., 24.), "SPY270108P00692000": (.1, 5.)}
    b = Wild(need=99); fast(b, 1, True, legs=[{**LEGS[1], "strike": 700.}, LEGS[2]]); assert [p for _, p in b.sent][-1] == 8.      # 700 - 692
