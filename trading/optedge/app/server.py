"""Local web server for the dashboard.

It listens on this computer only. Because it can place (paper) trades and holds broker keys, it also
refuses requests that did not come from its own page: the Host header must be local (stops DNS
rebinding), and every change needs the page's origin and a secret token created at start-up.
"""
from __future__ import annotations

import csv
import io
import math
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..live.broker import BrokerError
from ..live.clock import sessions_since
from ..live.quotes import QuoteError
from ..live.service import ActionError, Service

STATIC = Path(__file__).with_name("static")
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
    risk: float | None = None
    auto: bool | None = None
    brake: bool | None = None
    account: str | None = None
    start: float | None = None


class Start(BaseModel):
    start: float


class Keys(BaseModel):
    key: str = Field(max_length=200)
    secret: str = Field(max_length=200)


def summary(trades: list[dict]) -> dict:
    """Results of closed trades."""
    r = np.array([t["pnl"] / (100 * t["contracts"] * t["maxloss"]) for t in trades]); p = np.array([t["pnl"] for t in trades])
    return {"n": len(trades)} | ({"pnl": p.sum(), "win": (p > 0).mean(), "avg_r": r.mean(), "best": p.max(), "worst": p.min(), "expected": np.mean([t.get("expected") or 0. for t in trades])} if len(trades) else {})


def create_app(service: Service, port: int, auto_every: float = 20.0) -> FastAPI:
    token = secrets.token_urlsafe(24); hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}; stop = threading.Event()

    def auto_loop():
        while not stop.wait(auto_every):
            try:
                service.auto_tick()
            except Exception as e:                    # the loop must survive anything; the user sees it in the log
                service.j.note(f"Automatic trading hit an error: {type(e).__name__}: {e}", "error"); stop.wait(60)

    @asynccontextmanager
    async def life(_):
        threading.Thread(target=auto_loop, daemon=True).start(); yield; stop.set()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=life); app.state.token = token

    @app.middleware("http")
    async def guard(req: Request, call_next):
        bad = req.headers.get("host") not in hosts or (req.method not in ("GET", "HEAD") and (req.headers.get("origin") not in {f"http://{h}" for h in hosts} or not secrets.compare_digest(req.headers.get("x-optedge-token", ""), token)))
        r = JSONResponse({"error": "This request did not come from the dashboard page. Reload the page."}, 403) if bad else await call_next(req)
        for k, v in HEADERS.items(): r.headers[k] = v
        return r

    for kind, code in ((ActionError, 409), (BrokerError, 502), (QuoteError, 503)):
        app.add_exception_handler(kind, lambda _, e, code=code: JSONResponse({"error": str(e)}, code))

    @app.get("/", response_class=HTMLResponse)
    def page(): return (STATIC / "index.html").read_text().replace("{{token}}", token)

    @app.get("/api/plan")
    def plan(force: bool = False): return JSONResponse(plain(service.plan(force) | {"settings": service.settings(), "log": service.j.notes(30)}))

    @app.get("/api/history")
    def history(): return JSONResponse(plain(service.history()))

    @app.get("/api/trades")
    def trades():
        a = service.account; closed = service.j.trades(a, "closed")
        for t in closed: t["held"] = sessions_since(date.fromisoformat(t["opened"]), date.fromisoformat(t["closed"]))
        return JSONResponse(plain({"closed": closed[::-1], "summary": summary(closed), "equity": service.j.equity(a), "start": float(service.j.get("start")) if a == "builtin" else None, "account": a}))

    @app.get("/api/trades.csv")
    def trades_csv():
        f = io.StringIO(); w = csv.writer(f); w.writerow(["id", "etf", "market state", "trade", "opened", "closed", "contracts", "legs", "entry (per share)", "exit (per share)", "max loss $", "profit $", "reason"])
        for t in service.j.trades(service.account, "open", "closed"):
            w.writerow([t["id"], t["sym"], t["state"], t["name"], t["opened"], t["closed"] or "", t["contracts"], " / ".join(f"{'+' if g['side'] > 0 else '-'}{g['qty']} {g['symbol']}" for g in t["legs"]), round(t["entry"], 4), "" if t["exit"] is None else round(t["exit"], 4), round(100 * t["contracts"] * t["maxloss"], 2), t["pnl"] if t["pnl"] is not None else "", t["reason"] or ""])
        return Response(f.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=trades.csv"})

    @app.get("/api/settings")
    def settings(): return service.settings()

    @app.post("/api/enter")
    def enter(b: Enter): return {"id": service.enter(b.ticket, b.contracts, b.price)}

    @app.post("/api/exit")
    def leave(b: Exit): return {"id": service.exit(b.id, b.price)}

    @app.post("/api/void")
    def void(b: Exit): service.void(b.id); return {"id": b.id}

    @app.post("/api/settings")
    def change(b: Change): return service.update(**b.model_dump())

    @app.post("/api/reset")
    def reset(b: Start): return service.reset_builtin(b.start)

    @app.post("/api/connect")
    def connect(b: Keys): return service.connect(b.key, b.secret)

    @app.post("/api/disconnect")
    def disconnect(): return service.disconnect()

    app.mount("/static", StaticFiles(directory=STATIC), name="static"); return app
