from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from hh import __version__
from hh import db
from hh.config import get_settings
from hh.flags import kill_switch_on, set_kill_switch
from hh.hardening import SecurityMiddleware, production_problems
from hh.preflight import run_preflight
from hh.security import require_admin


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        st = get_settings()
        if st.is_production:
            problems = [p for p in production_problems(st) if not p.startswith(("DATABASE_URL is SQLite", "STORAGE_BACKEND=local"))]
            if problems:
                raise RuntimeError("Refusing to start in production:\n - " + "\n - ".join(problems))
        db.init_db()
        yield

    prod = get_settings().is_production
    app = FastAPI(title="Houston Hammers Automation", version=__version__, lifespan=lifespan,
                  docs_url=None if prod else "/docs", redoc_url=None, openapi_url=None if prod else "/openapi.json")
    app.add_middleware(SecurityMiddleware)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/admin/preflight", dependencies=[Depends(require_admin)])
    def preflight() -> list[dict]:
        return [r.as_dict() for r in run_preflight(get_settings(), live=False)]

    @app.get("/admin/assets", dependencies=[Depends(require_admin)])
    def assets(status: str | None = None, limit: int = 100) -> list[dict]:
        from sqlalchemy import select

        from hh.models import SourceAsset

        with db.session_scope() as s:
            q = select(SourceAsset).order_by(SourceAsset.id.desc()).limit(min(limit, 500))
            if status:
                q = q.where(SourceAsset.status == status)
            return [dict(id=a.id, name=a.name, category=a.category, kind=a.kind, status=a.status,
                         reason=a.status_reason, rights=a.rights_status, event_date=a.event_date and a.event_date.isoformat(),
                         opponent=a.opponent) for a in s.scalars(q)]

    @app.post("/admin/assets/{asset_id}/rights/{status}", dependencies=[Depends(require_admin)])
    def set_rights(asset_id: int, status: str) -> dict:
        from fastapi import HTTPException

        from hh.models import SourceAsset

        if status not in ("unknown", "cleared", "restricted"):
            raise HTTPException(400, "bad status")
        with db.session_scope() as s:
            a = s.get(SourceAsset, asset_id)
            if not a:
                raise HTTPException(404, "no such asset")
            a.rights_status = status
        return {"id": asset_id, "rights": status}

    @app.get("/admin/comments", dependencies=[Depends(require_admin)])
    def comments(status: str | None = None, limit: int = 100) -> list[dict]:
        from sqlalchemy import select

        from hh.models import Comment

        with db.session_scope() as s:
            q = select(Comment).order_by(Comment.id.desc()).limit(min(limit, 500))
            if status:
                q = q.where(Comment.status == status)
            return [dict(id=c.id, user=c.username, text=c.text, intent=c.intent, confidence=c.confidence, status=c.status,
                         reason=c.reason, reply=c.reply_text) for c in s.scalars(q)]

    @app.get("/admin/escalations", dependencies=[Depends(require_admin)])
    def escalations(status: str | None = None) -> list[dict]:
        from sqlalchemy import select

        from hh.models import Escalation

        with db.session_scope() as s:
            q = select(Escalation).order_by(Escalation.id.desc()).limit(200)
            if status:
                q = q.where(Escalation.status == status)
            return [dict(code=e.code, source=e.source, user=e.username, category=e.category, text=e.text, status=e.status,
                         claimed_by=e.claimed_by, reply=e.reply_text) for e in s.scalars(q)]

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

    from hh.api.sms_webhook import router as sms_router

    from hh.api.meta_webhook import router as meta_router

    app.include_router(sms_router)
    app.include_router(meta_router)
    return app


app = create_app()
