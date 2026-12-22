"""Meta (Instagram) webhooks: verification handshake + signed event delivery."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging

from fastapi import APIRouter, HTTPException, Request, Response

from hh import config, db, jobs

router = APIRouter()
log = logging.getLogger(__name__)


def valid_meta_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header[len("sha256="):])


@router.get("/webhooks/meta")
def verify(request: Request) -> Response:
    st = config.get_settings()
    q = request.query_params
    if (st.meta_webhook_verify_token and q.get("hub.mode") == "subscribe"
            and hmac.compare_digest(q.get("hub.verify_token", ""), st.meta_webhook_verify_token)):
        return Response(q.get("hub.challenge", ""), media_type="text/plain")
    raise HTTPException(403, "verification failed")


def extract_comment_events(payload: dict) -> list[dict]:
    events = []
    for entry in payload.get("entry", []):
        for ch in entry.get("changes", []):
            if ch.get("field") not in ("comments", "live_comments"):
                continue
            v = ch.get("value", {})
            if not v.get("id"):
                continue
            frm = v.get("from") or {}
            events.append(dict(id=v["id"], text=v.get("text", ""), author_id=frm.get("id"), username=frm.get("username"),
                               media_id=(v.get("media") or {}).get("id"), parent_id=v.get("parent_id")))
    return events


@router.post("/webhooks/meta")
async def receive(request: Request) -> dict:
    st = config.get_settings()
    if not st.meta_app_secret:
        raise HTTPException(503, "META_APP_SECRET is not configured")
    body = await request.body()
    if not valid_meta_signature(body, request.headers.get("X-Hub-Signature-256"), st.meta_app_secret):
        raise HTTPException(403, "bad signature")
    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(400, "bad json")
    from hh import comments, dm  # noqa: F401  register handlers/commands

    with db.session_scope() as s:
        for ev in extract_comment_events(payload):
            jobs.enqueue(s, "process_comment", ev, dedupe_key=f"comment:{ev['id']}")
        for hook in EXTRA_EVENT_HANDLERS:  # Week 9 adds direct messages here
            hook(s, payload)
    return {"ok": True}


EXTRA_EVENT_HANDLERS: list = []
