from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from hh import __version__
from hh import db
from hh.config import get_settings
from hh.flags import kill_switch_on, set_kill_switch
from hh.preflight import run_preflight
from hh.security import require_admin


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db.init_db()
        yield

    app = FastAPI(title="Houston Hammers Automation", version=__version__, lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/admin/preflight", dependencies=[Depends(require_admin)])
    def preflight() -> list[dict]:
        return [r.as_dict() for r in run_preflight(get_settings(), live=False)]

    @app.get("/admin/kill-switch", dependencies=[Depends(require_admin)])
    def get_kill() -> dict:
        with db.session_scope() as s:
            return {"on": kill_switch_on(s)}

    @app.post("/admin/kill-switch/{state}", dependencies=[Depends(require_admin)])
    def put_kill(state: str) -> dict:
        on = state.lower() in ("on", "1", "true")
        with db.session_scope() as s:
            set_kill_switch(s, on, "admin")
        return {"on": on}

    return app


app = create_app()
