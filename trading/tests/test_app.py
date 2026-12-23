"""The web server, run for real on a free port: what it returns, and what it refuses."""
import json
import re
import socket
import threading
import time

import pytest
import requests
import uvicorn

from optedge.app.server import create_app, plain
from optedge.live.broker import BrokerError
from optedge.live.quotes import QuoteError
from optedge.live.service import Service
from tests.fakes import FakeAlpaca, Market


class Page:
    """Behaves like the dashboard page: knows the token and sends the right origin."""

    def __init__(self, tmp_path, make_broker=None):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); self.port = k.getsockname()[1]
        self.m = Market(path=[.002] * 8); self.s = Service(tmp_path, source=self.m, make_broker=make_broker or (lambda k, x: FakeAlpaca(self.m)), now=lambda: self.m.now, waits=(0, 0, 0)); self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(create_app(self.s, self.port, auto_every=1e6), host="127.0.0.1", port=self.port, log_level="error")); threading.Thread(target=self.server.run, daemon=True).start()
        while not self.server.started: time.sleep(.02)
        self.token = re.search(r'name="token" content="([^"]+)"', self.get("/").text)[1]; self.head = {"Origin": self.url, "X-Optedge-Token": self.token}

    def get(self, path, **kw): return requests.get(self.url + path, timeout=30, **kw)
    def post(self, path, body, **head): return requests.post(self.url + path, json=body, headers=self.head | head, timeout=30)


@pytest.fixture
def page(tmp_path):
    p = Page(tmp_path); yield p; p.server.should_exit = True


def test_page_and_files_are_served_with_safe_headers(page):
    r = page.get("/"); assert r.ok and "{{token}}" not in r.text and "script-src 'self'" in r.headers["Content-Security-Policy"] and r.headers["Cache-Control"] == "no-store"
    for f in ("app.js", "charts.js", "content.js", "app.css", "icon.svg", "research.json"): assert page.get(f"/static/{f}").ok, f
    assert page.get("/docs").status_code == 404 and page.get("/static/../server.py").status_code == 404


def test_requests_from_other_sites_are_refused(page):
    assert page.get("/api/plan", headers={"Host": "evil.example"}).status_code == 403                                   # DNS rebinding
    ok = {"risk": .02}; assert page.post("/api/settings", ok, Origin="https://evil.example").status_code == 403
    assert page.post("/api/settings", ok, **{"X-Optedge-Token": "guess"}).status_code == 403
    assert requests.post(page.url + "/api/settings", json=ok, timeout=30).status_code == 403 and page.s.settings()["risk"] == .04
    assert page.post("/api/settings", ok).json()["risk"] == .02


def test_a_trade_from_ticket_to_download(page):
    p = page.get("/api/plan").json(); k = next(e for e in p["entries"] if e["sym"] == "SPY")["ticket"]; assert p["settings"]["account"] == "builtin" and k["contracts"] >= 1
    tid = page.post("/api/enter", {"ticket": k["id"], "contracts": 2}).json()["id"]; assert page.get("/api/plan").json()["exits"][0]["trade"]["id"] == tid
    assert page.post("/api/exit", {"id": tid}).ok; t = page.get("/api/trades").json(); assert t["summary"]["n"] == 1 and t["closed"][0]["held"] == 0 and t["closed"][0]["pnl"] < 0
    c = page.get("/api/trades.csv").text.splitlines(); assert len(c) == 2 and c[1].startswith(f"{tid},SPY,up,") and len(page.get("/api/history").json()["QQQ"]) == 260


def test_mistakes_get_a_clear_answer(page):
    k = page.get("/api/plan").json()["entries"][0]["ticket"]; assert page.post("/api/enter", {"ticket": k["id"], "contracts": 0}).status_code == 422
    r = page.post("/api/enter", {"ticket": "SPY-old"}); assert r.status_code == 409 and "Prices moved" in r.json()["error"]
    assert page.post("/api/settings", {"risk": .5}).status_code == 409 and page.post("/api/exit", {"id": 99}).status_code == 409
    page.m.fail = QuoteError("Yahoo did not answer."); r = page.get("/api/plan?force=true"); assert r.status_code == 503 and r.json()["error"] == "Yahoo did not answer."


def test_refused_keys_are_not_saved_and_keys_never_come_back(tmp_path):
    class Refuses:
        def account(self): raise BrokerError("Alpaca refused these keys.")
    p = Page(tmp_path / "a", lambda k, s: Refuses()); r = p.post("/api/connect", {"key": "K", "secret": "S"}); assert r.status_code == 502 and not p.s.keyfile.exists() and p.s.account == "builtin"; p.server.should_exit = True
    p = Page(tmp_path / "b"); assert p.post("/api/connect", {"key": "MYKEY", "secret": "MYSECRET"}).ok and p.s.keyfile.stat().st_mode & 0o77 == 0
    for path in ("/", "/api/plan", "/api/settings", "/api/trades", "/api/trades.csv"): assert "MYSECRET" not in p.get(path).text and "MYKEY" not in p.get(path).text
    assert p.post("/api/disconnect", {}).ok and not p.s.keyfile.exists(); p.server.should_exit = True


def test_numbers_the_browser_cannot_read_become_null():
    import numpy as np
    x = plain({"a": np.float64("nan"), "b": [np.int64(3), np.inf, np.bool_(True)], "c": (1.5, None, "t")}); assert x == {"a": None, "b": [3, None, True], "c": [1.5, None, "t"]} and json.loads(json.dumps(x, allow_nan=False)) == x


def test_research_file_is_complete():
    from optedge.app.server import STATIC
    r = json.loads((STATIC / "research.json").read_text()); n = len(r["curve"]["d"]); assert all(len(r["curve"][k]) == n for k in ("s", "spy", "qqq", "dd_s", "dd_spy", "dd_qqq")) and r["curve"]["d"] == sorted(r["curve"]["d"])
    assert set(r["periods"]) == {"rebuilt", "design", "unseen", "all"} and [y["y"] for y in r["years"]] == list(range(1991, 2026)) and len(r["unseen_trades"]) == r["periods"]["unseen"]["trades"] and set(map(str, r["odds"]["risks"])) == set(r["rebuilt"]["fall_2008"])
