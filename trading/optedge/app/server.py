"""Local web server for the dashboard.

It listens on this computer only. Because it can place (paper) trades and holds broker keys, it also
refuses requests that did not come from its own page: the Host header must be local (stops DNS
rebinding), and every change needs the page's origin and a secret token created at start-up.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import mac
from ..live.broker import BrokerError
from ..live.clock import sessions_since
from ..live.desk import friday, title
from ..live.quotes import QuoteError
from ..live.service import SECOND, ActionError, Service
from ..rules import CALLS, ENGINES, SPREADS, SYMS

STATIC, REPLAY = Path(__file__).with_name("static"), Path(__file__).with_name("replay.json")      # the second is written by research/s121_results.py
HEADERS = {"Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'",
           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


def plain(x):
    """numpy -> Python, and NaN or infinity -> null, so the browser always gets valid JSON."""
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(x) else None
    return x


class Enter(BaseModel):
    ticket: str
    contracts: int | None = Field(None, ge=1, le=10_000)
    price: float | None = Field(None, ge=-10_000, le=10_000)


class Exit(BaseModel):
    id: int
    price: float | None = Field(None, ge=-10_000, le=10_000)


class Change(BaseModel):
    level: str | None = None
    auto: bool | None = None
    account: str | None = None
    start: float | None = None
    min_hold: int | None = None


class Start(BaseModel):
    start: float


class Keys(BaseModel):
    key: str = Field(max_length=200)
    secret: str = Field(max_length=200)


class Guard:
    """Refuses requests from other sites and adds the safety headers. Plain ASGI, so that the live stream passes through untouched."""

    def __init__(self, app, hosts: set[str], token: str): self.app, self.hosts, self.token = app, hosts, token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http": return await self.app(scope, receive, send)
        h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}; bad = h.get("host") not in self.hosts or (scope["method"] not in ("GET", "HEAD") and (h.get("origin") not in {f"http://{x}" for x in self.hosts} or not secrets.compare_digest(h.get("x-optedge-token", "").encode(), self.token.encode())))

        async def out(m):
            if m["type"] == "http.response.start": m = {**m, "headers": [x for x in m.get("headers", []) if x[0].decode().lower() != "cache-control"] + [(k.lower().encode(), v.encode()) for k, v in HEADERS.items()]}
            await send(m)
        await (JSONResponse({"error": "This request did not come from the dashboard page. Reload the page."}, 403) if bad else self.app)(scope, receive, out)


def rerun(seen: dict, done: dict | None) -> dict:
    """Join what the filter saw with what the backtest did. Trades: first and last day, QQQ?, put spread?, contracts, profit, daily results, sessions until the time limit."""
    if not done: raise ActionError("There is no replay for that year.")
    n = min(len(seen["days"]), len(done["equity"])); D = [date.fromisoformat(d) for d in seen["days"]]

    def limit(a: int) -> int: return max(sessions_since(D[a], friday(D[a], SPREADS)), 1)
    for s, x in zip(SYMS, done["score"]): seen["etf"][s]["score"] = x[:n]      # the tested score: the models of today differ by about 0.02, because every new day changes their random draws
    return {**seen, "days": seen["days"][:n], "real": done["real"], "equity": done["equity"][:n], "trades": [[*t, limit(t[0]) if t[3] else CALLS.sessions] for t in done["trades"] if t[0] < n]}


def summary(trades: list[dict]) -> dict:
    """Results of closed trades, in total and by engine."""
    def one(q):
        p = np.array([t["pnl"] for t in q]); r = np.array([t["pnl"] / (100 * t["contracts"] * t["maxloss"]) for t in q]); w, l = r[p > 0], r[p <= 0]; return {"n": len(q)} | ({"pnl": p.sum(), "win": (p > 0).mean(), "avg": r.mean(), "avg_win": w.mean() if len(w) else None, "avg_loss": l.mean() if len(l) else None, "best": p.max(), "worst": p.min()} if len(q) else {})
    return one(trades) | {k: one([t for t in trades if t["engine"] == k]) for k in ENGINES}


def dress(trades: list[dict]) -> list[dict]:
    """Closed trades with their name and how long they were held, newest first."""
    return [t | {"held": sessions_since(date.fromisoformat(t["opened"]), date.fromisoformat(t["closed"])), "title": title(t)} for t in reversed(trades)]


def create_app(service: Service, port: int, every: float = 5.0) -> FastAPI:
    token, run = secrets.token_urlsafe(24), secrets.token_hex(6); stop = threading.Event(); feed = service.feed; past: dict[int, dict] = {}

    def loop():
        """The system itself. It must survive anything; the user sees problems on the page and in the log."""
        said = None
        while not stop.is_set():
            try: mac.keep_awake(service.status()); service.beat(); said = None
            except Exception as e:
                text = str(e) if isinstance(e, (QuoteError, BrokerError, ActionError)) else f"{type(e).__name__}: {e}"; feed.emit("trouble", text=text)
                if text != said: service.j.note(text, "warning" if isinstance(e, QuoteError) else "error"); said = text
                stop.wait(30)
            stop.wait(every)

    @asynccontextmanager
    async def life(_):
        threading.Thread(target=loop, daemon=True).start(); yield; stop.set()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=life); app.state.stop = stop; app.add_middleware(Guard, hosts={f"127.0.0.1:{port}", f"localhost:{port}"}, token=token)
    for kind, code in ((ActionError, 409), (BrokerError, 502), (QuoteError, 503)): app.add_exception_handler(kind, lambda _, e, code=code: JSONResponse({"error": str(e)}, code))

    @app.get("/", response_class=HTMLResponse)
    def page(): return (STATIC / "index.html").read_text().replace("{{token}}", token).replace("{{run}}", run)

    @app.get("/api/live")
    async def live(req: Request):
        """Everything that happens, as it happens (server-sent events)."""
        try: n = int(req.headers.get("last-event-id", ""))
        except ValueError: n = -1
        pack = lambda x: f"id: {x['n']}\nevent: {x['kind']}\ndata: {json.dumps(plain(x))}\n\n"

        async def stream():
            nonlocal n; feed.watch(1); quiet = 0
            try:
                if not 0 <= n <= feed.n:
                    n = feed.n
                    for k in ("mind", "plan"):
                        if x := feed.newest(k): yield pack(x)
                yield f'retry: 2000\n\nevent: hello\ndata: "{run}"\n\n'                  # a page from before a restart sees another name here and reloads itself
                while not stop.is_set() and not await req.is_disconnected():
                    for x in feed.after(n): n = x["n"]; quiet = 0; yield pack(x)
                    quiet += 1
                    if quiet % 60 == 0: yield ": still here\n\n"
                    await asyncio.sleep(.25)
            finally: feed.watch(-1)
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/api/plan")
    def plan(force: bool = False): return JSONResponse(plain(service.plan(force) | {"settings": service.settings(), "log": service.j.notes(30)}))

    @app.get("/api/log")
    def log(): return service.j.notes(30)

    @app.get("/api/history")
    def history(): return JSONResponse(plain(service.history()))

    @app.get("/api/outlook/{tid}")
    def outlook(tid: int): return JSONResponse(plain(service.outlook(tid)))

    @app.get("/api/replay/{year}")
    def replay(year: int):
        """A past year for the time machine: what the filter saw each day, and the tested trades and account of that year (from $100,000)."""
        if year not in past: past[year] = plain(rerun(service.replay(year), json.loads(REPLAY.read_text()).get(str(year))))
        return JSONResponse(past[year])

    @app.get("/api/trades")
    def trades():
        a = service.account; closed = service.j.trades(a, "closed"); return JSONResponse(plain({"closed": dress(closed), "summary": summary(closed), "equity": service.j.equity(a), "start": float(service.j.get("start")) if a == "builtin" else None, "account": a}))

    @app.get("/api/rival")
    def rival():
        """The challenger: what it holds and would do now, the race against the main account, the big funds and the bond market."""
        p = service.rival(); closed = service.j.trades(SECOND, "closed")
        for e in p["entries"]:
            if o := e.get("ticket", {}).get("odds"): e["ticket"]["odds"] = {k: v for k, v in o.items() if k not in ("paths", "grid")}
        return JSONResponse(plain(p | {"closed": dress(closed), "summary": summary(closed)}))

    @app.get("/api/trades.csv")
    def trades_csv(who: str = "main"):
        f = io.StringIO(); w = csv.writer(f); w.writerow(["id", "etf", "engine", "score", "opened", "closed", "contracts", "legs", "entry (per share)", "exit (per share)", "max loss $", "profit $", "reason"])
        for t in service.j.trades(SECOND if who == SECOND else service.account, "open", "closed"): w.writerow([t["id"], t["sym"], t["engine"], "" if t["score"] is None else round(t["score"], 3), t["opened"], t["closed"] or "", t["contracts"], " / ".join(f"{'+' if g['side'] > 0 else '-'}{g['qty']} {g['symbol']}" for g in t["legs"]), round(t["entry"], 4), "" if t["exit"] is None else round(t["exit"], 4), round(100 * t["contracts"] * t["maxloss"], 2), t["pnl"] if t["pnl"] is not None else "", t["reason"] or ""])
        return Response(f.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=trades.csv"})

    @app.get("/api/settings")
    def settings(): return service.settings()

    @app.post("/api/enter")
    def enter(b: Enter): return {"id": service.enter(b.ticket, b.contracts, b.price)} | service.again()

    @app.post("/api/exit")
    def leave(b: Exit): return {"id": service.exit(b.id, b.price)} | service.again()

    @app.post("/api/void")
    def void(b: Exit): service.void(b.id); return {"id": b.id} | service.again()

    @app.post("/api/settings")
    def change(b: Change): return service.update(**b.model_dump()) | service.again()

    @app.post("/api/reset")
    def reset(b: Start): return service.reset_builtin(b.start) | service.again()

    @app.post("/api/connect")
    def connect(b: Keys): return service.connect(b.key, b.secret) | service.again()

    @app.post("/api/disconnect")
    def disconnect(): return service.disconnect() | service.again()

    app.mount("/static", StaticFiles(directory=STATIC), name="static"); return app
