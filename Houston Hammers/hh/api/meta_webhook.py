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


def escape_unicode(body: bytes) -> bytes:
    """Meta computes the signature over the payload with every non-ASCII character
    written as a lowercase \\uXXXX escape (surrogate pairs above the BMP)."""
    out = []
    for ch in body.decode("utf-8", errors="replace"):
        o = ord(ch)
        if o < 128:
            out.append(ch)
        elif o < 0x10000:
            out.append(f"\\u{o:04x}")
        else:
            o -= 0x10000
            out.append(f"\\u{0xD800 + (o >> 10):04x}\\u{0xDC00 + (o & 0x3FF):04x}")
    return "".join(out).encode()


def valid_meta_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Accepts the signature over the raw bytes or over Meta's escaped-unicode form (emoji in comments)."""
    if not header or not header.startswith("sha256="):
        return False
    given = header[len("sha256="):]
    for candidate in (body, escape_unicode(body)):
        if hmac.compare_digest(hmac.new(app_secret.encode(), candidate, hashlib.sha256).hexdigest(), given):
            return True
    return False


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
            cid = v.get("id") or v.get("comment_id")   # key differs between Instagram Login and Facebook Login payloads
            if not cid:
                continue
            frm = v.get("from") or {}
            events.append(dict(id=cid, text=v.get("text", ""), author_id=frm.get("id"), username=frm.get("username"),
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
