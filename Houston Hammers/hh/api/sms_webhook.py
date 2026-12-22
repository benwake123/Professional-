from __future__ import annotations

import hmac

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from hh import config, db
from hh import comments, dm, publisher  # noqa: F401  register RETRY, REPLY, IGNORE, INBOX commands + DM sender
from hh.models import Draft, SmsMessage
from hh.sms import deliver, get_sender, valid_twilio_signature
from hh.sms_router import handle_inbound
from hh.storage import LocalStorage, get_storage

router = APIRouter()
EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response/>'
WEBHOOK_PATH = "/webhooks/twilio/sms"


@router.post(WEBHOOK_PATH)
async def twilio_inbound(request: Request) -> Response:
    st = config.get_settings()
    if not st.twilio_auth_token:
        raise HTTPException(503, "Twilio is not configured")
    form = {k: str(v) for k, v in (await request.form()).items()}
    base = st.hh_public_base_url.rstrip("/") if st.hh_public_base_url else None
    url = f"{base}{WEBHOOK_PATH}" if base else str(request.url)
    if not valid_twilio_signature(url, form, request.headers.get("X-Twilio-Signature"), st.twilio_auth_token):
        raise HTTPException(403, "bad signature")
    sid, frm, body = form.get("MessageSid"), form.get("From", ""), form.get("Body", "")
    with db.session_scope() as s:
        try:
            with s.begin_nested():
                s.add(SmsMessage(direction="in", phone=frm, body=body, twilio_sid=sid))
                s.flush()
        except IntegrityError:  # Twilio retried a webhook we already processed
            return Response(EMPTY_TWIML, media_type="application/xml")
        sender = get_sender(st)
        for o in handle_inbound(s, frm, body, st):
            deliver(s, sender, o.to, o.body, o.related)
    return Response(EMPTY_TWIML, media_type="application/xml")


def _valid_preview(d: Draft | None, token: str) -> bool:
    return bool(d and hmac.compare_digest(d.preview_token, token) and d.status in ("pending", "held", "approved")
                and d.media_key is not None)


@router.get("/preview/{code}/{token}", response_class=HTMLResponse)
def preview(code: int, token: str) -> str:
    from html import escape

    with db.session_scope() as s:
        d = s.get(Draft, code - 1000)
        if not _valid_preview(d, token):
            raise HTTPException(404, "preview not available")
        media = f"/preview/{code}/{token}/media"
        tag = (f'<video src="{media}" controls playsinline style="max-width:100%;max-height:70vh"></video>'
               if d.media_type == "reel" else f'<img src="{media}" style="max-width:100%;max-height:70vh">')
        return (f"<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
                f"<body style='font-family:sans-serif;max-width:640px;margin:1rem auto;padding:0 1rem'>"
                f"<h2>Draft #{d.code} (v{d.revision}) - {escape(d.status)}</h2>{tag}"
                f"<p style='white-space:pre-wrap'>{escape(d.caption)}</p>"
                f"<p><small>Reply by text: APPROVE {d.code} / REJECT {d.code}. Expires {d.expires_at:%Y-%m-%d %H:%M} UTC.</small></p>")


@router.get("/preview/{code}/{token}/media")
def preview_media(code: int, token: str):
    with db.session_scope() as s:
        d = s.get(Draft, code - 1000)
        if not _valid_preview(d, token):
            raise HTTPException(404, "preview not available")
        key = d.media_key
    storage = get_storage()
    if isinstance(storage, LocalStorage):
        return FileResponse(storage.local_path(key))
    url = storage.public_url(key)
    if not url:
        raise HTTPException(404, "media unavailable")
    return RedirectResponse(url)


@router.get("/media/{key:path}")
def signed_media(key: str, exp: int, sig: str):
    """Serves media to Instagram via short-lived signed links only."""
    import time

    from hh.storage import sign_media

    secret = config.get_settings().hh_secret_key
    storage = get_storage()
    if not secret or exp < time.time() or not hmac.compare_digest(sign_media(secret, key, exp), sig):
        raise HTTPException(403, "invalid or expired link")
    if not isinstance(storage, LocalStorage) or not storage.exists(key):
        raise HTTPException(404, "not found")
    return FileResponse(storage.local_path(key))
