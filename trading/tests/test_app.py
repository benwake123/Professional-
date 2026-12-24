"""The web server, run for real on a free port: what it returns, what it streams, and what it refuses."""
import json
import re
import socket
import threading
import time
from datetime import date
from types import SimpleNamespace

import pytest
import requests
import uvicorn

from optedge.app import server
from optedge.app.server import REPLAY, STATIC, create_app, plain, rerun
from optedge.live import clock
from optedge.live.broker import BrokerError
from optedge.live.quotes import QuoteError
from optedge.live.service import Service
from tests.fakes import FakeAlpaca, Market, Scores

AWAKE = []; server.mac = SimpleNamespace(keep_awake=AWAKE.append)      # the app asks for it, but a test must not keep the real computer awake


class Page:
    """Behaves like the dashboard page: knows the token and sends the right origin."""

    def __init__(self, tmp_path, make_broker=None, every=1e6, auto=False):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); self.port = k.getsockname()[1]
        self.m = Market(path=[.001] * 8); self.s = Service(tmp_path, source=self.m, make_broker=make_broker or (lambda k, x: FakeAlpaca(self.m)), now=lambda: self.m.now, waits=(0, 0, 0), brain=Scores({"SPY": .3, "QQQ": .7})); self.s.j.set("auto", auto); self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(create_app(self.s, self.port, every=every), host="127.0.0.1", port=self.port, log_level="error", timeout_graceful_shutdown=1)); threading.Thread(target=self.server.run, daemon=True).start()
        while not self.server.started: time.sleep(.02)
        self.token = re.search(r'name="token" content="([^"]+)"', self.get("/").text)[1]; self.head = {"Origin": self.url, "X-Optedge-Token": self.token}

    def get(self, path, **kw): return requests.get(self.url + path, timeout=30, **kw)
    def post(self, path, body, **head): return requests.post(self.url + path, json=body, headers=self.head | head, timeout=30)

    def listen(self, want, after=None, seconds=10):
        """Read the live stream until an event of kind `want` arrives; returns everything heard."""
        out = []; r = requests.get(self.url + "/api/live", stream=True, timeout=seconds, headers={"Last-Event-ID": str(after)} if after is not None else {}); kind = None
        for line in r.iter_lines(chunk_size=1, decode_unicode=True):
            if line.startswith("event: "): kind = line[7:]
            if line.startswith("data: ") and kind != "hello": out.append((kind, json.loads(line[6:])))
            if out and out[-1][0] == want: r.close(); return out


@pytest.fixture
def page(tmp_path): p = Page(tmp_path); yield p; p.server.should_exit = True


def test_page_and_files_are_served_with_safe_headers(page):
    r = page.get("/"); assert r.ok and "{{token}}" not in r.text and "script-src 'self'" in r.headers["Content-Security-Policy"] and r.headers["Cache-Control"] == "no-store"
    for f in STATIC.iterdir(): assert page.get(f"/static/{f.name}").ok, f
    assert page.get("/docs").status_code == 404 and page.get("/static/../server.py").status_code == 404 and not re.search(r"(src|href)=\"https?:", r.text)


def test_requests_from_other_sites_are_refused(page):
    for path in ("/api/plan", "/api/live"): assert page.get(path, headers={"Host": "evil.example"}).status_code == 403                                   # DNS rebinding
    ok = {"level": "careful"}; assert page.post("/api/settings", ok, Origin="https://evil.example").status_code == 403
    assert page.post("/api/settings", ok, **{"X-Optedge-Token": "guess"}).status_code == 403 and page.post("/api/settings", ok, **{"X-Optedge-Token": "é"}).status_code in (400, 403)
    assert requests.post(page.url + "/api/settings", json=ok, timeout=30).status_code == 403 and page.s.settings()["level"] == "standard"
    assert page.post("/api/settings", ok).json()["level"] == "careful"


def test_a_trade_from_ticket_to_download(page):
    p = page.get("/api/plan").json(); k = next(e for e in p["entries"] if e["sym"] == "SPY")["ticket"]; assert p["settings"]["account"] == "builtin" and k["contracts"] >= 1
    tid = page.post("/api/enter", {"ticket": k["id"], "contracts": 2}).json()["id"]; assert page.get("/api/plan").json()["exits"][0]["trade"]["id"] == tid and page.get(f"/api/outlook/{tid}").json()["trade"]["id"] == tid
    assert page.post("/api/exit", {"id": tid}).ok; t = page.get("/api/trades").json(); assert t["summary"]["n"] == t["summary"]["spreads"]["n"] == 1 and t["summary"]["calls"] == {"n": 0} and t["closed"][0]["held"] == 0 and t["closed"][0]["pnl"] < 0 and "put spread" in t["closed"][0]["title"]
    c = page.get("/api/trades.csv").text.splitlines(); assert len(c) == 2 and c[1].startswith(f"{tid},SPY,spreads,0.3,") and page.get("/api/history").json()["QQQ"]


def test_the_challenger_trades_by_itself_and_has_its_own_page_and_download(page):
    t0 = time.time()
    while not page.s.j.get("rival_done") and time.time() - t0 < 10: time.sleep(.05)
    r = page.get("/api/rival").json(); assert [(e["sym"], e["action"]) for e in r["entries"]] == [("TLT", "NONE"), ("QQQ", "DONE"), ("SPY", "DONE")] and len(r["exits"]) == 2 and r["closed"] == [] and r["summary"]["bondcalls"] == {"n": 0}
    c = r["race"]; assert .99 < c["now"]["main"] < 1 and .99 < c["now"]["rival"] < 1 and len(r["twin"]["exits"]) == 2 and page.s.j.trades("builtin") == [] and c["winner"] is None and c["length"] == 250 and len(c["days"]) == len(c["main"]) == len(c["rival"]) and r["equity"] < r["start"] == 100_000
    mine, its = (page.get(f"/api/trades.csv{q}").text.splitlines() for q in ("", "?who=rival")); assert len(mine) == 1 and [x.split(",")[1:3] for x in its[1:]] == [["QQQ", "calls"], ["SPY", "spreads"]] and page.get("/api/plan").json()["exits"] == []
    assert page.post("/api/exit", {"id": r["exits"][0]["trade"]["id"]}).status_code == 409                    # it belongs to the challenger: nobody closes it by hand


def test_mistakes_get_a_clear_answer(page):
    k = page.get("/api/plan").json()["entries"][0]["ticket"]; assert page.post("/api/enter", {"ticket": k["id"], "contracts": 0}).status_code == 422
    r = page.post("/api/enter", {"ticket": "SPY-old"}); assert r.status_code == 409 and "Prices moved" in r.json()["error"]
    assert page.post("/api/settings", {"level": "crazy"}).status_code == 409 and page.post("/api/settings", {"min_hold": 9}).status_code == 409 and page.post("/api/exit", {"id": 99}).status_code == 409 and page.get("/api/outlook/99").status_code == 409
    page.m.fail = QuoteError("Yahoo did not answer."); r = page.get("/api/plan?force=true"); assert r.status_code == 503 and r.json()["error"] == "Yahoo did not answer."


def test_it_trades_by_itself_and_the_page_hears_every_step(tmp_path):
    p = Page(tmp_path, every=.05, auto=True); heard = p.listen("entered"); kinds = [k for k, _ in heard]; assert "mind" in kinds and "plan" in kinds and heard[-1][1]["trade"]["status"] == "open" and p.s.feed.watchers in (0, 1); t0 = time.time()
    while not p.s.j.get("auto_done") and time.time() - t0 < 10: time.sleep(.05)
    assert p.s.j.get("auto_done") == "2026-06-01" and len(p.s.j.trades("builtin", "open")) == 2; n = heard[-1][1]["n"]; again = p.listen("plan", after=n); assert again[0][1]["n"] == n + 1      # after a lost connection nothing is missed
    p.m.fail = QuoteError("Yahoo did not answer."); p.m.go(date(2026, 6, 2), 11, 0); assert p.listen("trouble", after=p.s.feed.n)[-1][1]["text"] == "Yahoo did not answer."; p.server.should_exit = True
    assert "next_decision" in AWAKE[-1]                        # it asked the computer to stay awake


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


def test_the_page_can_tell_that_the_program_was_restarted(page):
    run = re.search(r'name="run" content="([^"]+)"', page.get("/").text)[1]; r = requests.get(page.url + "/api/live", stream=True, timeout=10); kind = said = None
    for line in r.iter_lines(chunk_size=1, decode_unicode=True):
        if line.startswith("event: "): kind = line[7:]
        if line.startswith("data: ") and kind == "hello": said = json.loads(line[6:]); break
    r.close(); assert said == run and page.post("/api/settings", {"level": "careful"}).ok and "careful" in page.get("/api/log").json()[0]["text"]


def test_the_results_on_the_page_are_those_of_the_locked_tests():
    """The years 2023 to 2026 were opened once. If one of these numbers moves, something was run again that should not have been."""
    R = json.loads((STATIC / "research.json").read_text()); u, now, both = (R["periods"][k]["standard"] for k in ("unseen", "y2026", "both")); assert (u["cagr"], u["sharpe"], u["dd"], u["trades"], u["win"], u["win_calls"], u["win_spreads"]) == (65.3, 1.18, -45.6, 1367, 64.8, 49.6, 86.8) and (now["trades"], now["win"], now["dd"]) == (401, 54.1, -43.9) and (both["cagr"], both["sharpe"], both["dd"], both["trades"]) == (39.4, .89, -45.6, 1768)
    y = {r["y"]: r["standard"] for r in R["years"]}; assert [y[k] for k in (2023, 2024, 2025, 2026)] == [72.1, 87.0, 39.3, -17.1] == [r["v2"] for r in R["rival"]["years"][-4:]] and list(y) == list(range(1997, 2027)) and len({len(v) for v in R["curve"].values()}) == 1 and set(R["odds"]) == set(R["levels"]) == {"careful", "standard", "aggressive"}


def test_every_year_of_the_time_machine_fits_together():
    """The calendar here does not know the unplanned closures: four days in September 2001, two in October 2012, a few single ones."""
    for year, q in json.loads(REPLAY.read_text()).items():
        d = date(int(year), 1, 1); days = []; n = len(q["equity"])
        while d.year == int(year): days += [d.isoformat()] if clock.is_session(d) else []; d = date.fromordinal(d.toordinal() + 1)
        seen = {"year": int(year), "days": days, "etf": {"SPY": {"score": []}, "QQQ": {"score": []}}}; r = rerun(seen, q); assert len(r["days"]) == len(r["equity"]) == n and all(len(r["etf"][s]["score"]) == n for s in r["etf"]) and q["real"] == (year >= "2011"), year
        assert n > 240 and n >= len(days) - (12 if year == "2026" else 4) and all(0 <= t[0] <= t[1] and t[4] >= 1 and len(t[6]) == t[1] - t[0] and t[7] >= 1 for t in r["trades"]), year


def test_the_scripts_import_only_what_exists():
    js = {f.name: f.read_text() for f in STATIC.glob("*.js")}; made = {n: set(re.findall(r"^export (?:async )?(?:const|let|class|function) (\w+)", t, re.M)) | {x for line in re.findall(r"^export const (.+)$", t, re.M) for x in re.findall(r"(?:^|, )(\w+) = ", line)} for n, t in js.items()}
    wanted = [(n, x.split(" as ")[0].strip(), f) for n, t in js.items() for names, f in re.findall(r'import \{([^}]+)\} from "\./([\w.]+)"', t) for x in names.split(",")]; assert len(wanted) > 30 and not [w for w in wanted if w[1] not in made[w[2]]]
