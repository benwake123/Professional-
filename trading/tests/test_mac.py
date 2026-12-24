"""The background service on a Mac: awake when it matters, and never started twice."""
from datetime import datetime

from optedge import mac
from optedge.live import clock


def test_the_mac_stays_awake_around_the_decision_and_only_then(monkeypatch):
    class Running: poll = staticmethod(lambda: None)
    asked = []; monkeypatch.setattr(mac.sys, "platform", "darwin"); monkeypatch.setattr(mac, "_caffeine", None)
    def at(*t): n = len(asked); mac.keep_awake(clock.status(datetime(*t, tzinfo=clock.ET)), lambda a: asked.append(a) or Running()); return len(asked) - n
    assert [at(2026, 6, 1, 12, 0), at(2026, 6, 1, 15, 30), at(2026, 6, 1, 15, 36), at(2026, 6, 1, 15, 40), at(2026, 6, 1, 15, 50), at(2026, 6, 1, 20, 0)] == [0, 1, 0, 0, 0, 0] and asked[0][0].endswith("caffeinate") and {"-i", "-s"} < set(asked[0]) and asked[0][-1] == "2100"      # one request lasts until five minutes after the close
    mac._caffeine = None; assert [at(2026, 6, 1, 15, 19), at(2026, 6, 1, 15, 47)] == [0, 1] and asked[-1][-1] == "1080"      # woken up in the middle of it
    mac._caffeine = None; assert at(2026, 12, 24, 12, 40) == 1                                              # the market closes early that day


def test_a_port_without_the_dashboard_counts_as_free(): assert not mac.running(9)
