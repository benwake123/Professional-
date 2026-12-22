"""Comment handling: classify -> verified answer or human escalation.

Safety rules (all enforced in code, none left to a model):
  * auto-reply only for allow-listed FAQ intents with FRESH verified data and
    confidence >= threshold, with no sensitive category and agreement between
    rules and the optional LLM classifier;
  * default mode is `shadow` (record what would be sent, send nothing);
  * the kill switch, an hourly cap and one-reply-per-comment are always checked;
  * sponsorships, media, complaints, injuries, controversies, refunds,
    partnerships and unknown questions always go to people;
  * comments are never deleted automatically."""
from __future__ import annotations

import logging
import string
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from hh import approvals, jobs, scheduler
from hh.ai import AiClient, get_ai_client
from hh.alerts import staff_alert  # noqa: F401
from hh.approvals import Outbound
from hh.audit import audit
from hh.classifier import SENSITIVE, classify, llm_intent
from hh.config import Settings, get_settings, get_tuning
from hh.flags import kill_switch_on
from hh.instagram import GraphError, InstagramClient
from hh.knowledge import faq_is_fresh, next_game
from hh.models import Comment, Draft, Escalation, Faq
from hh.render.brand import load_brand
from hh.templates import game_when
from hh.util import normalize_phone, utcnow

log = logging.getLogger(__name__)
COMMENT_LIMIT = 2200


@dataclass
class Decision:
    action: str        # auto_reply | engage | escalate | spam | ignore
    intent: str
    confidence: float
    category: str | None = None
    reply: str | None = None
    reason: str = ""


# ------------------------------------------------------------ verified answers
def render_answer(s: Session, faq: Faq, now: datetime) -> str | None:
    """Fill placeholders from verified team data. Any missing value -> None (escalate)."""
    names = {n for _, n, _, _ in string.Formatter().parse(faq.answer) if n}
    ctx: dict[str, str] = {"team": load_brand().team_name}
    g = next_game(s, now)
    fresh = g is not None and (now - g.verified_at).days <= get_tuning().comments.max_game_data_age_days
    if g and fresh:
        day, time_ = game_when(g)
        ctx.update(next_game_date=day, next_game_time=time_, next_game_opponent=g.opponent)
        for k, v in (("next_game_venue", g.venue), ("ticket_url", g.ticket_url), ("broadcast", g.broadcast_info)):
            if v:
                ctx[k] = v
    if not names <= ctx.keys():
        return None
    return faq.answer.format_map(ctx)


# ------------------------------------------------------------ decision
def decide(s: Session, st: Settings, c: Comment, now: datetime, ai: AiClient | None = None) -> Decision:
    tun = get_tuning().comments
    faqs = list(s.scalars(select(Faq).where(Faq.active)))
    cl = classify(c.text, faqs)
    if cl.category:
        return Decision("escalate", cl.intent, cl.confidence, cl.category, reason=f"sensitive: {cl.category}")
    if cl.intent == "spam":
        return Decision("spam", "spam", cl.confidence, reason="spam pattern")
    faq = next((f for f in faqs if f.intent == cl.intent), None)
    if faq is not None:
        if ai is not None:  # optional second opinion; must agree and may veto
            allowed = [f.intent for f in faqs] + ["compliment", "other", *SENSITIVE]
            res = llm_intent(s, ai, c.text, allowed)
            if res and res[0] in SENSITIVE:
                return Decision("escalate", res[0], res[1], res[0], reason=f"LLM flagged sensitive: {res[0]}")
            if res and res[0] != cl.intent:
                return Decision("escalate", cl.intent, cl.confidence, reason=f"classifiers disagree ({cl.intent} vs {res[0]})")
        if c.parent_id:
            return Decision("escalate", cl.intent, cl.confidence, reason="question inside a reply thread")
        if cl.confidence < tun.auto_reply_threshold:
            return Decision("escalate", cl.intent, cl.confidence, reason=f"confidence {cl.confidence} below {tun.auto_reply_threshold}")
        if not faq_is_fresh(faq, now):
            return Decision("escalate", cl.intent, cl.confidence, reason="FAQ answer is stale or unverified")
        answer = render_answer(s, faq, now)
        if answer is None:
            return Decision("escalate", cl.intent, cl.confidence, reason="verified data missing or stale for this answer")
        who = f"@{c.username} " if c.username else ""
        return Decision("auto_reply", cl.intent, cl.confidence, reply=(who + answer)[:COMMENT_LIMIT], reason="verified FAQ")
    if cl.intent == "compliment":
        if tun.engagement_replies and tun.engagement_templates and not c.parent_id and (hash_id(c.ig_comment_id) % max(1, tun.engagement_every_n) == 0):
            tpl = tun.engagement_templates[hash_id(c.ig_comment_id) // 7 % len(tun.engagement_templates)]
            return Decision("engage", "compliment", cl.confidence, reply=(f"@{c.username} " if c.username else "") + tpl, reason="engagement")
        return Decision("ignore", "compliment", cl.confidence, reason="compliment, no reply needed")
    if cl.intent == "question":
        return Decision("escalate", "question", cl.confidence, "unknown", reason="question with no verified answer")
    return Decision("ignore", cl.intent, cl.confidence, reason="no action needed")


def hash_id(s: str) -> int:
    return sum(ord(ch) * (i + 1) for i, ch in enumerate(s))


# ------------------------------------------------------------ escalation
def post_context(s: Session, media_id: str | None) -> str | None:
    if not media_id:
        return None
    d = s.scalar(select(Draft).where(Draft.instagram_media_id == media_id))
    if d and d.caption:
        return d.caption[:60].replace("\n", " ")
    return None


def staff_map(st: Settings) -> dict[str, str]:
    out = {normalize_phone(p): f"staff {p[-4:]}" for p in st.escalation_numbers if normalize_phone(p)}
    out.update(approvals.approver_map(st))
    return out


def escalate(s: Session, st: Settings, *, source: str, ref_id: str, username: str | None, text: str, category: str,
             media_id: str | None = None, note: str = "") -> tuple[Escalation, list[Outbound]]:
    ctx = post_context(s, media_id)
    e = Escalation(source=source, ref_id=ref_id, username=username, text=text[:1000], category=category, post_context=ctx)
    s.add(e)
    s.flush()
    audit(s, "system", "escalated", subject=str(e.code), detail={"category": category, "source": source})
    tip = ""
    if category in ("sponsorship", "partnership", "media_inquiry"):
        tip = "\nTip: reply asking them to DM or email you; do not discuss terms publicly."
    kind = "comment" if source == "comment" else "DM"
    public = "Comment replies are PUBLIC." if source == "comment" else "Replies are sent as a private message."
    body = (f"HH inquiry #{e.code} [{category}] {kind} from @{username or 'unknown'}"
            + (f' on post "{ctx}"' if ctx else "") + f': "{text[:300]}"\n'
            f"Reply: REPLY {e.code} <message>  |  IGNORE {e.code}\n{public}{tip}"
            + (f"\nNote: {note}" if note else ""))
    return e, [Outbound(n, body, f"inquiry:{e.code}") for n in sorted({normalize_phone(p) for p in st.escalation_numbers} - {None})]


# ------------------------------------------------------------ processing
def process_comment(s: Session, st: Settings, p: dict, client: InstagramClient | None = None, ai: AiClient | None = None,
                    now: datetime | None = None) -> list[Outbound]:
    now = now or utcnow()
    if str(p.get("author_id")) == str(st.instagram_user_id):
        return []  # never respond to ourselves
    c = Comment(ig_comment_id=str(p["id"]), media_id=p.get("media_id"), parent_id=p.get("parent_id"), author_id=p.get("author_id"),
                username=p.get("username"), text=p.get("text", ""), received_at=now)
    try:
        with s.begin_nested():
            s.add(c)
            s.flush()
    except IntegrityError:
        return []  # duplicate webhook delivery
    tun = get_tuning().comments
    d = decide(s, st, c, now, ai if ai is not None else get_ai_client(st))
    c.intent, c.confidence, c.category, c.reason, c.handled_at = d.intent, d.confidence, d.category, d.reason, now
    out: list[Outbound] = []

    def to_human(reason: str) -> None:
        c.status, c.reason = "escalated", reason
        _, msgs = escalate(s, st, source="comment", ref_id=c.ig_comment_id, username=c.username, text=c.text,
                           category=d.category or d.intent if d.category or d.intent in SENSITIVE else "unknown", media_id=c.media_id,
                           note=reason)
        out.extend(msgs)

    if d.action == "spam":
        c.status = "spam"
    elif d.action == "ignore":
        c.status = "ignored"
    elif d.action == "escalate":
        to_human(d.reason)
    else:  # auto_reply | engage
        n_hour = s.scalar(select(func.count()).select_from(Comment).where(Comment.status.in_(("auto_replied", "shadow_replied")),
                                                                         Comment.handled_at >= now - timedelta(hours=1))) or 0
        if kill_switch_on(s):
            to_human("kill switch is on; answer manually")
        elif n_hour >= tun.max_auto_replies_per_hour:
            to_human("hourly auto-reply cap reached")
        elif tun.mode != "live":
            c.status, c.reply_text = "shadow_replied", d.reply
        else:
            try:
                client = client or InstagramClient(st, _token(s, st))
                c.reply_id = client.reply_to_comment(c.ig_comment_id, d.reply or "")
                c.status, c.reply_text = "auto_replied", d.reply
                audit(s, "system", "auto_reply", subject=c.ig_comment_id, detail={"intent": d.intent})
            except Exception as e:  # noqa: BLE001  outcome unknown -> never blindly retry; hand to a human
                log.exception("auto-reply failed")
                c.status = "failed"
                to_human(f"auto-reply failed ({type(e).__name__}); check whether it posted")
    return out


def _token(s: Session, st: Settings) -> str | None:
    from hh.publisher import _token as tok

    return tok(s, st)


@jobs.register("process_comment")
def _job(payload: dict) -> None:
    from hh import db
    from hh.sms import deliver, get_sender

    st = get_settings()
    with db.session_scope() as s:
        out = process_comment(s, st, payload)
        sender = get_sender(st)
        for o in out:
            deliver(s, sender, o.to, o.body, o.related)


# ------------------------------------------------------------ staff replies (SMS)
def _send_comment_reply(s: Session, st: Settings, esc: Escalation, text: str) -> str | None:
    return InstagramClient(st, _token(s, st)).reply_to_comment(esc.ref_id, text)


REPLY_SENDERS = {"comment": _send_comment_reply}   # Week 9 adds "dm"
REPLY_LIMITS = {"comment": COMMENT_LIMIT, "dm": 1000}


def _reply_cmd(s: Session, phone: str, code: int | None, rest: str, st: Settings, now) -> list[Outbound]:
    e = s.get(Escalation, code - 2000) if code and code >= 2000 else None
    if e is None:
        return [Outbound(phone, "Usage: REPLY <inquiry id> <message>")]
    text = rest.strip()
    if not text:
        return [Outbound(phone, f"Usage: REPLY {e.code} <message>")]
    size = len(text.encode("utf-8")) if e.source == "dm" else len(text)   # Meta limits DMs to 1000 BYTES
    if size > REPLY_LIMITS.get(e.source, COMMENT_LIMIT):
        return [Outbound(phone, f"Message too long ({size}/{REPLY_LIMITS.get(e.source, COMMENT_LIMIT)}{' bytes' if e.source == 'dm' else ''}).")]
    who = staff_map(st).get(phone, phone[-4:])
    claim = s.execute(update(Escalation).where(Escalation.id == e.id, Escalation.status == "open")
                      .values(status="replying", claimed_by=who))
    s.refresh(e)
    if claim.rowcount != 1:
        return [Outbound(phone, f"Inquiry #{e.code} is already {e.status}" + (f" ({e.claimed_by})." if e.claimed_by else "."))]
    sender = REPLY_SENDERS.get(e.source)
    try:
        if sender is None:
            raise RuntimeError(f"replying to {e.source} is not enabled")
        sender(s, st, e, text)  # staff wording is posted exactly as typed
    except Exception as ex:  # noqa: BLE001
        e.status, e.claimed_by = "open", None
        log.warning("staff reply failed: %s", ex)
        return [Outbound(phone, f"Could not post reply to #{e.code}: {str(ex)[:150]}. It is still open; try again.")]
    e.status, e.reply_text, e.replied_at = "replied", text, now or utcnow()
    if e.source == "comment":
        c = s.scalar(select(Comment).where(Comment.ig_comment_id == e.ref_id))
        if c:
            c.status, c.reply_text = "staff_replied", text
    audit(s, who, "staff_reply", subject=str(e.code))
    others = [Outbound(p, f"Inquiry #{e.code} was answered by {who}.", f"inquiry:{e.code}") for p in staff_map(st) if p != phone]
    return [Outbound(phone, f"Posted reply to #{e.code} (@{e.username}).")] + others


def _ignore_cmd(s: Session, phone: str, code: int | None, rest: str, st: Settings, now) -> list[Outbound]:
    e = s.get(Escalation, code - 2000) if code and code >= 2000 else None
    if e is None:
        return [Outbound(phone, "Usage: IGNORE <inquiry id>")]
    res = s.execute(update(Escalation).where(Escalation.id == e.id, Escalation.status == "open").values(status="closed"))
    s.refresh(e)
    if res.rowcount != 1:
        return [Outbound(phone, f"Inquiry #{e.code} is already {e.status}.")]
    audit(s, staff_map(st).get(phone, phone), "escalation_closed", subject=str(e.code))
    return [Outbound(phone, f"Inquiry #{e.code} closed without a reply.")]


def _inbox_cmd(s: Session, phone: str, code: int | None, rest: str, st: Settings, now) -> list[Outbound]:
    rows = s.scalars(select(Escalation).where(Escalation.status == "open").order_by(Escalation.id)).all()
    if not rows:
        return [Outbound(phone, "No open inquiries.")]
    return [Outbound(phone, "Open: " + "; ".join(f"#{e.code} {e.category} @{e.username}" for e in rows[:10]))]


def _register() -> None:
    from hh import sms_router

    sms_router.EXTRA_COMMANDS.update({"REPLY": (_reply_cmd, "staff"), "IGNORE": (_ignore_cmd, "staff"),
                                      "CLOSE": (_ignore_cmd, "staff"), "INBOX": (_inbox_cmd, "staff")})


_register()


# ------------------------------------------------------------ reminders
@scheduler.task
def remind_open_escalations() -> None:
    from hh import db
    from hh.sms import deliver, get_sender

    st = get_settings()
    hours = get_tuning().comments.escalation_reminder_hours
    now = utcnow()
    with db.session_scope() as s:
        sender = get_sender(st)
        for e in s.scalars(select(Escalation).where(Escalation.status == "open")):
            last = e.reminded_at or e.created_at
            if now - last >= timedelta(hours=hours):
                e.reminded_at = now
                for n in sorted({normalize_phone(p) for p in st.escalation_numbers} - {None}):
                    deliver(s, sender, n, f"Reminder: inquiry #{e.code} [{e.category}] from @{e.username} is still unanswered. "
                                          f"REPLY {e.code} <message> or IGNORE {e.code}", f"inquiry:{e.code}")
