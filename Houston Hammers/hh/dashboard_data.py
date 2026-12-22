"""Read/write helpers for the admin dashboard (kept free of UI code so they are testable)."""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from hh import jobs
from hh.config import Settings
from hh.flags import kill_switch_on, set_kill_switch
from hh.models import (AiUsage, AuditLog, Candidate, Comment, Draft, Escalation, Job, PostMetrics, SourceAsset)
from hh.preflight import run_preflight
from hh.util import utcnow


def overview(s: Session) -> dict:
    def count(model, *cond):
        return s.scalar(select(func.count()).select_from(model).where(*cond)) or 0

    now = utcnow()
    return {
        "kill_switch": kill_switch_on(s),
        "drafts_waiting": count(Draft, Draft.status.in_(("pending", "held"))),
        "drafts_approved_unpublished": count(Draft, Draft.status.in_(("approved", "publishing"))),
        "published_7d": count(Draft, Draft.status == "published", Draft.published_at >= now - timedelta(days=7)),
        "publish_failed": count(Draft, Draft.status == "publish_failed"),
        "open_inquiries": count(Escalation, Escalation.status == "open"),
        "assets_needing_rights": count(SourceAsset, SourceAsset.status.in_(("stored", "ready")), SourceAsset.rights_status == "unknown"),
        "candidates_shortlisted": count(Candidate, Candidate.status.in_(("auto_draft", "shortlist"))),
        "jobs_failed": count(Job, Job.status == "failed"),
        "jobs_queued": count(Job, Job.status == "queued"),
        "ai_spend_month": round(float(s.scalar(select(func.coalesce(func.sum(AiUsage.cost_usd), 0.0)).where(
            AiUsage.at >= now.replace(day=1, hour=0, minute=0, second=0, microsecond=0))) or 0), 4),
    }


def drafts(s: Session, status: str | None = None, limit: int = 50) -> list[dict]:
    q = select(Draft).order_by(Draft.id.desc()).limit(limit)
    if status:
        q = q.where(Draft.status == status)
    return [dict(code=d.code, revision=d.revision, status=d.status, template=d.template, type=d.media_type, score=d.score,
                 caption=d.caption[:120], expires=d.expires_at, permalink=d.permalink, error=d.publish_error) for d in s.scalars(q)]


def assets(s: Session, limit: int = 100) -> list[dict]:
    return [dict(id=a.id, name=a.name, category=a.category, kind=a.kind, status=a.status, rights=a.rights_status,
                 reason=a.status_reason, event_date=a.event_date, opponent=a.opponent)
            for a in s.scalars(select(SourceAsset).order_by(SourceAsset.id.desc()).limit(limit))]


def set_rights(s: Session, asset_id: int, status: str, actor: str = "dashboard") -> None:
    from hh.audit import audit

    if status not in ("unknown", "cleared", "restricted"):
        raise ValueError("bad rights status")
    a = s.get(SourceAsset, asset_id)
    if a is None:
        raise ValueError("no such asset")
    a.rights_status = status
    audit(s, actor, "rights_changed", subject=str(asset_id), detail={"status": status})


def candidates(s: Session, status: str | None = None, limit: int = 100) -> list[dict]:
    q = select(Candidate).order_by(Candidate.asset_id.desc(), Candidate.rank).limit(limit)
    if status:
        q = q.where(Candidate.status == status)
    return [dict(id=c.id, asset=c.asset_id, rank=c.rank, start=c.start, end=c.end, score=c.score, rules=c.s_rules, ai=c.s_ai,
                 confidence=c.confidence, status=c.status, reasons="; ".join(c.reasons or [])) for c in s.scalars(q)]


def queue_reel(s: Session, candidate_id: int) -> bool:
    c = s.get(Candidate, candidate_id)
    if c is None:
        return False
    j = jobs.enqueue(s, "make_reel", {"asset_id": c.asset_id, "start": c.start, "end": c.end, "template": "match_highlight",
                                      "candidate_id": c.id, "score": c.score}, dedupe_key=f"manual_reel:{c.id}")
    return j is not None


def inbox(s: Session) -> dict:
    return {"escalations": [dict(code=e.code, source=e.source, user=e.username, category=e.category, text=e.text[:200], status=e.status,
                                 claimed_by=e.claimed_by) for e in s.scalars(select(Escalation).order_by(Escalation.id.desc()).limit(100))],
            "comments": [dict(user=c.username, text=c.text[:150], intent=c.intent, conf=c.confidence, status=c.status, reason=c.reason,
                              would_reply=c.reply_text) for c in s.scalars(select(Comment).order_by(Comment.id.desc()).limit(100))]}


def audit_tail(s: Session, n: int = 100) -> list[dict]:
    return [dict(at=a.at, actor=a.actor, action=a.action, subject=a.subject) for a in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(n))]


def health(st: Settings) -> list[dict]:
    return [r.as_dict() for r in run_preflight(st, live=False)]


def toggle_kill_switch(s: Session, on: bool) -> None:
    set_kill_switch(s, on, "dashboard")


def kpis(s: Session, days: int = 30) -> dict:
    """The success measures from the plan: publish success, duplicates, processing time, approval, auto-reply accuracy."""
    since = utcnow() - timedelta(days=days)
    ds = list(s.scalars(select(Draft).where(Draft.created_at >= since)))
    decided = [d for d in ds if d.status in ("approved", "publishing", "published", "publish_failed", "rejected")]
    approved = [d for d in decided if d.status != "rejected"]
    attempted = [d for d in ds if d.status in ("published", "publish_failed")]
    published = [d for d in ds if d.status == "published"]
    media_ids = [d.instagram_media_id for d in published if d.instagram_media_id]
    mins = [(d.decided_at - d.created_at).total_seconds() / 60 for d in decided if d.decided_at]
    cs = list(s.scalars(select(Comment).where(Comment.received_at >= since)))
    auto = [c for c in cs if c.status == "auto_replied"]
    return {
        "window_days": days,
        "drafts": len(ds),
        "approval_rate": round(len(approved) / len(decided), 3) if decided else None,
        "publish_success_rate": round(len(published) / len(attempted), 3) if attempted else None,
        "duplicate_posts": len(media_ids) - len(set(media_ids)),
        "median_minutes_to_decision": round(sorted(mins)[len(mins) // 2], 1) if mins else None,
        "comments": len(cs),
        "auto_replies": len(auto),
        "shadow_replies_to_review": sum(1 for c in cs if c.status == "shadow_replied"),
        "escalated": sum(1 for c in cs if c.status == "escalated"),
        "note": "Incorrect auto-replies must be counted by a human reviewing shadow/auto replies; flag them and divide by auto_replies.",
    }
