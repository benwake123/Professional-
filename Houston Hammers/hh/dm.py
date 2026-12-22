"""Optional direct-message module. Same safety rules as comments, plus:
  * only user-initiated conversations; we never message first;
  * replies are checked against the response window at SEND time;
  * SMS to staff carries minimal personal data; message text is purged after retention."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from hh import comments, jobs, scheduler
from hh.ai import AiClient, get_ai_client
from hh.approvals import Outbound
from hh.audit import audit
from hh.comments import Decision, decide, escalate
from hh.config import Settings, get_settings, get_tuning
from hh.flags import kill_switch_on
from hh.instagram import InstagramClient
from hh.models import Comment, DmMessage, Escalation
from hh.util import utcnow

log = logging.getLogger(__name__)


def extract_dm_events(payload: dict) -> list[dict]:
    out = []
    for entry in payload.get("entry", []):
        for m in entry.get("messaging", []):
            msg = m.get("message") or {}
            if not msg.get("mid") or msg.get("is_echo") or not msg.get("text"):
                continue
            out.append(dict(mid=msg["mid"], sender_id=str((m.get("sender") or {}).get("id")), text=msg["text"],
                            recipient_id=str((m.get("recipient") or {}).get("id")), ts=m.get("timestamp")))
    return out


def _hook(s: Session, payload: dict) -> None:
    if not get_tuning().dm.enabled:
        return
    for ev in extract_dm_events(payload):
        jobs.enqueue(s, "process_dm", ev, dedupe_key=f"dm:{ev['mid']}")


def register_webhook() -> None:
    from hh.api import meta_webhook

    if _hook not in meta_webhook.EXTRA_EVENT_HANDLERS:
        meta_webhook.EXTRA_EVENT_HANDLERS.append(_hook)


def _short(sender_id: str) -> str:
    return f"user…{sender_id[-4:]}"


def process_dm(s: Session, st: Settings, p: dict, client: InstagramClient | None = None, ai: AiClient | None = None,
               now: datetime | None = None) -> list[Outbound]:
    now = now or utcnow()
    tun = get_tuning()
    if str(p["sender_id"]) == str(st.instagram_user_id):
        return []
    m = DmMessage(mid=p["mid"], sender_id=str(p["sender_id"]), text=p.get("text", "")[:2000], received_at=now)
    try:
        with s.begin_nested():
            s.add(m)
            s.flush()
    except IntegrityError:
        return []
    probe = Comment(ig_comment_id=m.mid, username=None, text=m.text, parent_id=None)
    d: Decision = decide(s, st, probe, now, ai if ai is not None else get_ai_client(st))
    m.intent, m.confidence, m.reason = d.intent, d.confidence, d.reason
    out: list[Outbound] = []

    def to_human(reason: str) -> None:
        m.status, m.reason = "escalated", reason
        open_esc = s.scalar(select(Escalation).where(Escalation.source == "dm", Escalation.ref_id == m.sender_id, Escalation.status == "open"))
        if open_esc:   # same conversation: update silently, do not text staff again
            open_esc.text = (open_esc.text + "\n" + m.text)[-1000:]
            open_esc.last_user_message_at = now
            m.escalation_id = open_esc.id
            return
        cat = d.category or (d.intent if d.intent in comments.SENSITIVE else "unknown")
        e, msgs = escalate(s, st, source="dm", ref_id=m.sender_id, username=_short(m.sender_id), text=m.text[:200], category=cat, note=reason)
        e.last_user_message_at = now
        m.escalation_id = e.id
        out.extend(msgs)

    if d.action == "spam":
        m.status = "spam"
    elif d.action in ("ignore", "engage"):
        m.status = "ignored"
    elif d.action == "escalate":
        to_human(d.reason)
    else:  # auto_reply
        if kill_switch_on(s):
            to_human("kill switch is on; answer manually")
        elif tun.comments.mode != "live":
            m.status, m.reply_text = "shadow_replied", (d.reply or "").replace(f"@{probe.username} ", "")
        else:
            try:
                text = (d.reply or "").encode("utf-8")[: tun.dm.max_reply_chars].decode("utf-8", errors="ignore")
                client = client or InstagramClient(st, comments._token(s, st))
                client.send_dm(m.sender_id, text)
                m.status, m.reply_text = "auto_replied", text
                audit(s, "system", "dm_auto_reply", subject=m.mid, detail={"intent": d.intent})
            except Exception as e:  # noqa: BLE001
                log.exception("DM auto-reply failed")
                to_human(f"auto-reply failed ({type(e).__name__}); check whether it was sent")
    return out


@jobs.register("process_dm")
def _job(payload: dict) -> None:
    from hh import db
    from hh.sms import deliver, get_sender

    st = get_settings()
    with db.session_scope() as s:
        out = process_dm(s, st, payload)
        sender = get_sender(st)
        for o in out:
            deliver(s, sender, o.to, o.body, o.related)


def _send_dm_reply(s: Session, st: Settings, esc: Escalation, text: str) -> str | None:
    """Window is checked here, at send time, never assumed."""
    window = timedelta(hours=get_tuning().dm.window_hours)
    if not esc.last_user_message_at or utcnow() - esc.last_user_message_at > window:
        raise RuntimeError(f"the {get_tuning().dm.window_hours}-hour reply window has closed; contact them another way")
    return InstagramClient(st, comments._token(s, st)).send_dm(esc.ref_id, text)


comments.REPLY_SENDERS["dm"] = _send_dm_reply
register_webhook()


@scheduler.task
def purge_old_dm_text() -> None:
    from hh import db

    cutoff = utcnow() - timedelta(days=get_tuning().dm.retention_days)
    with db.session_scope() as s:
        for m in s.scalars(select(DmMessage).where(DmMessage.received_at < cutoff, DmMessage.text != "")):
            m.text, m.reply_text = "", None
        for e in s.scalars(select(Escalation).where(Escalation.source == "dm", Escalation.created_at < cutoff, Escalation.status != "open", Escalation.text != "")):
            e.text = ""
