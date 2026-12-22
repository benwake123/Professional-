"""Two-person approval state machine.

pending --both approve--> approved
pending --any reject-->   rejected   (derivatives purged, originals kept)
pending --no reply by expiry--> expired (never published)
pending <-> held         (HOLD pauses; APPROVE releases)
EDIT creates a new revision, invalidating earlier approvals and restarting expiry.

Every state change is a conditional UPDATE, so two near-simultaneous replies
can never both "win"."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from hh import jobs
from hh.audit import audit
from hh.config import Settings, get_tuning
from hh.models import Approval, Draft, DraftRevision
from hh.util import gen_secret, utcnow

log = logging.getLogger(__name__)


@dataclass
class Outbound:
    to: str
    body: str
    related: str | None = None


@dataclass
class Result:
    outbound: list[Outbound] = field(default_factory=list)


# ------------------------------------------------------------------ helpers
def approver_map(s: Settings) -> dict[str, str]:
    from hh.util import normalize_phone

    out = {}
    for name, phone in s.approvers:
        p = normalize_phone(phone)
        if p:
            out[p] = name
    return out


def get_by_code(s: Session, code: int) -> Draft | None:
    return s.get(Draft, code - 1000) if code >= 1000 else None


def preview_url(d: Draft, st: Settings) -> str:
    base = (st.hh_public_base_url or "http://localhost:8000").rstrip("/")
    return f"{base}/preview/{d.code}/{d.preview_token}"


def _local(dt: datetime, tz: str) -> str:
    from datetime import timezone

    return dt.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(tz)).strftime("%b %d %I:%M %p %Z")


def request_message(d: Draft, st: Settings) -> str:
    cap = d.caption if len(d.caption) <= 140 else d.caption[:137] + "..."
    return (f"HH draft #{d.code} v{d.revision} ({d.media_type}, {d.template}): \"{cap}\"\n"
            f"Preview: {preview_url(d, st)}\n"
            f"Reply APPROVE {d.code} / REJECT {d.code} / HOLD {d.code} / EDIT {d.code} <new caption>\n"
            f"Expires {_local(d.expires_at, st.timezone)}")


def _notify_all(st: Settings, body: str, related: str, exclude: str | None = None) -> list[Outbound]:
    return [Outbound(p, body, related) for p in approver_map(st) if p != exclude]


# ------------------------------------------------------------------ creation
def create_draft(s: Session, *, caption: str, media_key: str | None, media_type: str = "reel",
                 template: str = "manual", asset_id: int | None = None, score: float | None = None,
                 features: dict | None = None, scheduled_for: datetime | None = None,
                 now: datetime | None = None) -> Draft:
    now = now or utcnow()
    tun = get_tuning().approval
    d = Draft(asset_id=asset_id, template=template, media_type=media_type, caption=caption.strip(),
              media_key=media_key, status="pending", preview_token=gen_secret(24), score=score,
              features=features, scheduled_for=scheduled_for, expires_at=now + timedelta(hours=tun.expiry_hours),
              created_at=now, revision=1)
    s.add(d)
    s.flush()
    s.add(DraftRevision(draft_id=d.id, revision=1, caption=d.caption, created_by="system", at=now))
    audit(s, "system", "draft_created", subject=str(d.code), detail={"template": template})
    return d


def submit_for_approval(s: Session, d: Draft, st: Settings) -> Result:
    return Result(_notify_all(st, request_message(d, st), f"draft:{d.code}"))


# ------------------------------------------------------------------ transitions
def _transition(s: Session, d: Draft, from_status: tuple[str, ...], to_status: str, *, reason: str | None = None,
                now: datetime | None = None) -> bool:
    res = s.execute(update(Draft).where(Draft.id == d.id, Draft.status.in_(from_status), Draft.revision == d.revision)
                    .values(status=to_status, decided_at=now or utcnow(), decision_reason=reason))
    s.refresh(d)
    return res.rowcount == 1


def _expire_if_due(s: Session, d: Draft, now: datetime) -> bool:
    if d.status in ("pending", "held") and d.expires_at <= now:
        if _transition(s, d, ("pending", "held"), "expired", reason="no response before expiry", now=now):
            audit(s, "system", "draft_expired", subject=str(d.code))
        return True
    return d.status == "expired"


def approvals_for(s: Session, d: Draft) -> list[Approval]:
    return list(s.scalars(select(Approval).where(Approval.draft_id == d.id, Approval.revision == d.revision,
                                                 Approval.decision == "approve")))


def approve(s: Session, d: Draft, phone: str, st: Settings, raw: str = "", now: datetime | None = None) -> Result:
    now = now or utcnow()
    who = approver_map(st)
    name = who[phone]
    if _expire_if_due(s, d, now):
        return Result([Outbound(phone, f"Draft #{d.code} expired and will not be published.")])
    if d.status not in ("pending", "held"):
        return Result([Outbound(phone, f"Draft #{d.code} is already {d.status}.")])
    row = s.scalar(select(Approval).where(Approval.draft_id == d.id, Approval.revision == d.revision, Approval.approver_phone == phone))
    if row:
        row.decision, row.at, row.raw_text = "approve", now, raw[:500]
    else:
        s.add(Approval(draft_id=d.id, revision=d.revision, approver_phone=phone, approver_name=name, decision="approve",
                       raw_text=raw[:500], at=now))
    s.flush()
    audit(s, name, "approve", subject=str(d.code), detail={"revision": d.revision})
    if d.status == "held":
        _transition(s, d, ("held",), "pending", now=now)
        d.decided_at = None
    have = {a.approver_phone for a in approvals_for(s, d)}
    need = get_tuning().approval.required_approvals
    if len(have) >= need and _transition(s, d, ("pending",), "approved", reason="all required approvals received", now=now):
        audit(s, "system", "draft_approved", subject=str(d.code))
        body = f"Draft #{d.code} APPROVED by {', '.join(who[p] for p in sorted(have))}. It will be published."
        return Result(_notify_all(st, body, f"draft:{d.code}"))
    waiting = [n for p, n in who.items() if p not in have]
    return Result([Outbound(phone, f"Recorded. Waiting for {', '.join(waiting) or 'another approval'} on #{d.code}.")])


def reject(s: Session, d: Draft, phone: str, st: Settings, reason: str = "", raw: str = "",
           now: datetime | None = None) -> Result:
    now = now or utcnow()
    who = approver_map(st)
    name = who[phone]
    if _expire_if_due(s, d, now):
        return Result([Outbound(phone, f"Draft #{d.code} already expired.")])
    if d.status not in ("pending", "held"):
        return Result([Outbound(phone, f"Draft #{d.code} is already {d.status}.")])
    row = s.scalar(select(Approval).where(Approval.draft_id == d.id, Approval.revision == d.revision, Approval.approver_phone == phone))
    if row:
        row.decision, row.at, row.raw_text = "reject", now, raw[:500]
    else:
        s.add(Approval(draft_id=d.id, revision=d.revision, approver_phone=phone, approver_name=name, decision="reject",
                       raw_text=raw[:500], at=now))
    s.flush()
    if not _transition(s, d, ("pending", "held"), "rejected", reason=(reason or f"rejected by {name}")[:300], now=now):
        return Result([Outbound(phone, f"Draft #{d.code} is already {d.status}.")])
    audit(s, name, "reject", subject=str(d.code), detail={"reason": reason})
    if get_tuning().approval.purge_rejected_media:
        jobs.enqueue(s, "purge_draft_media", {"draft_id": d.id}, dedupe_key=f"purge:{d.id}")
    body = f"Draft #{d.code} REJECTED by {name}" + (f" ({reason})" if reason else "") + ". It will not be published."
    return Result(_notify_all(st, body, f"draft:{d.code}"))


def hold(s: Session, d: Draft, phone: str, st: Settings, now: datetime | None = None) -> Result:
    now = now or utcnow()
    name = approver_map(st)[phone]
    if _expire_if_due(s, d, now) or d.status != "pending":
        return Result([Outbound(phone, f"Draft #{d.code} is {d.status}; cannot hold.")])
    if _transition(s, d, ("pending",), "held", now=now):
        d.decided_at = None
        audit(s, name, "hold", subject=str(d.code))
        return Result(_notify_all(st, f"Draft #{d.code} put on HOLD by {name}. APPROVE {d.code} to release it.", f"draft:{d.code}"))
    return Result([Outbound(phone, f"Draft #{d.code} is {d.status}; cannot hold.")])


def edit(s: Session, d: Draft, phone: str, st: Settings, new_caption: str, now: datetime | None = None) -> Result:
    now = now or utcnow()
    who = approver_map(st)
    name = who[phone]
    new_caption = new_caption.strip()
    limit = get_tuning().approval.max_caption_chars
    if not new_caption:
        return Result([Outbound(phone, f"Usage: EDIT {d.code} <new caption>")])
    if len(new_caption) > limit:
        return Result([Outbound(phone, f"Caption too long ({len(new_caption)}/{limit}).")])
    if _expire_if_due(s, d, now) or d.status not in ("pending", "held"):
        return Result([Outbound(phone, f"Draft #{d.code} is {d.status}; cannot edit.")])
    res = s.execute(update(Draft).where(Draft.id == d.id, Draft.revision == d.revision, Draft.status.in_(("pending", "held")))
                    .values(revision=d.revision + 1, caption=new_caption, status="pending", decided_at=None,
                            preview_token=gen_secret(24),
                            expires_at=now + timedelta(hours=get_tuning().approval.expiry_hours)))
    s.refresh(d)
    if res.rowcount != 1:
        return Result([Outbound(phone, f"Draft #{d.code} changed; try again.")])
    s.add(DraftRevision(draft_id=d.id, revision=d.revision, caption=new_caption, created_by=name, at=now))
    audit(s, name, "edit", subject=str(d.code), detail={"revision": d.revision})
    body = f"Draft #{d.code} edited by {name} (now v{d.revision}); earlier approvals no longer count.\n" + request_message(d, st)
    return Result(_notify_all(st, body, f"draft:{d.code}"))


def expire_due(s: Session, st: Settings, now: datetime | None = None) -> Result:
    """Expire overdue drafts and tell the approvers. Run from the worker tick."""
    now = now or utcnow()
    out = Result()
    for d in s.scalars(select(Draft).where(Draft.status.in_(("pending", "held")), Draft.expires_at <= now)):
        if _transition(s, d, ("pending", "held"), "expired", reason="no response before expiry", now=now):
            audit(s, "system", "draft_expired", subject=str(d.code))
            out.outbound += _notify_all(st, f"Draft #{d.code} EXPIRED with no decision. It will not be published.", f"draft:{d.code}")
    return out


# ------------------------------------------------------------------ purge job
@jobs.register("purge_draft_media")
def _purge(payload: dict) -> None:
    """Delete generated derivatives of a rejected draft. Original uploads and
    minimal decision metadata are kept."""
    from hh import db
    from hh.storage import get_storage

    with db.session_scope() as s:
        d = s.get(Draft, payload["draft_id"])
        if not d or d.status != "rejected":
            return
        if d.media_key:
            get_storage().delete(d.media_key)
        d.media_key, d.caption = None, ""
        audit(s, "system", "draft_purged", subject=str(d.code))
