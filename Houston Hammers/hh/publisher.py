"""Publishing: the deterministic gate between "approved" and Instagram.

The AI/agent layer can never publish. Only this module does, and only after
re-verifying approvals, rights, account state and the kill switch.

Flow (each tick advances every draft one safe step; every step is idempotent):
  approved --gate+claim--> publishing --create container--> (poll) FINISHED
           --media_publish--> published
Uncertain outcomes are reconciled by asking Instagram for the container state
instead of blindly retrying (prevents duplicate posts)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from hh import approvals, db
from hh.alerts import staff_alert
from hh.approvals import Outbound
from hh.audit import audit
from hh.config import Settings, get_settings, get_tuning
from hh.flags import kill_switch_on
from hh.instagram import GraphError, InstagramClient
from hh.models import Draft, SourceAsset
from hh.secretstore import get_secret, put_secret
from hh.storage import Storage, get_storage
from hh.util import utcnow

log = logging.getLogger(__name__)
HASHTAG_LIMIT = 30


# ----------------------------------------------------------------- the gate
def gate(s: Session, d: Draft, st: Settings, storage: Storage, now: datetime) -> list[str]:
    """Return a list of reasons this draft must NOT be published (empty = OK)."""
    t = get_tuning()
    problems: list[str] = []
    if d.status not in ("approved", "publishing"):
        problems.append(f"status is {d.status}")
    allowed = approvals.approver_map(st)
    valid = {a.approver_phone for a in approvals.approvals_for(s, d) if a.approver_phone in allowed}
    if len(valid) < t.approval.required_approvals:
        problems.append("required approvals not present for the current revision")
    if d.asset_id:
        a = s.get(SourceAsset, d.asset_id)
        if a is None or a.rights_status != "cleared":
            problems.append("footage rights are not cleared")
    if not d.caption.strip():
        problems.append("empty caption")
    if len(d.caption) > t.approval.max_caption_chars:
        problems.append("caption too long")
    if d.caption.count("#") > HASHTAG_LIMIT:
        problems.append(f"more than {HASHTAG_LIMIT} hashtags")
    keys = d.media_keys if d.media_type == "carousel" else [d.media_key]
    if not keys or not all(keys):
        problems.append("no media attached")
    else:
        video, photo = (".mp4", ".mov"), (".jpg", ".jpeg")
        ok_ext = {"reel": video, "image": photo, "carousel": video + photo}.get(d.media_type, ())
        for k in keys:
            if not storage.exists(k):
                problems.append(f"media {k} is missing from storage")
            elif not k.lower().endswith(ok_ext):
                problems.append(f"{d.media_type} media must be {'/'.join(ok_ext)} (got {k})")
    if d.template == "sponsor_spotlight" or (d.asset_id and (s.get(SourceAsset, d.asset_id) or SourceAsset()).category == "Sponsorships"):
        if not any(term in d.caption.lower() for term in t.publish.sponsor_disclosure_terms):
            problems.append("sponsored content needs a disclosure (e.g. #ad / Paid partnership)")
    since = now - timedelta(hours=24)
    n = s.scalar(select(func.count()).select_from(Draft).where(Draft.published_at >= since)) or 0
    if n >= t.publish.max_per_day:
        problems.append(f"daily publish cap reached ({t.publish.max_per_day})")
    return problems


# ----------------------------------------------------------------- helpers
def _token(s: Session, st: Settings) -> str | None:
    return get_secret(s, st, "instagram_access_token") or st.instagram_access_token


def _notify_approvers(st: Settings, text: str, d: Draft) -> list[Outbound]:
    return approvals._notify_all(st, text, f"draft:{d.code}")


def _fail(s: Session, d: Draft, st: Settings, reason: str) -> list[Outbound]:
    d.status, d.publish_error, d.decided_at = "publish_failed", reason[:500], utcnow()
    audit(s, "system", "publish_failed", subject=str(d.code), detail={"reason": reason[:300]})
    msg = f"Draft #{d.code} could NOT be published: {reason[:200]}. Reply RETRY {d.code} after it is fixed."
    return _notify_approvers(st, msg, d) + staff_alert(st, msg)


def _backoff(d: Draft, now: datetime, t_max: int) -> bool:
    """Schedule a retry. Returns False when attempts are exhausted."""
    d.publish_attempts = (d.publish_attempts or 0) + 1
    if d.publish_attempts >= t_max:
        return False
    d.next_attempt_at = now + timedelta(minutes=2 ** d.publish_attempts)
    return True


def _claim(s: Session, d: Draft, now: datetime) -> bool:
    res = s.execute(update(Draft).where(Draft.id == d.id, Draft.status == "approved")
                    .values(status="publishing", publish_started_at=now, publish_error=None))
    s.refresh(d)
    return res.rowcount == 1


def _create_containers(client: InstagramClient, d: Draft, storage: Storage, ttl: int) -> tuple[str, dict]:
    def url(k: str) -> str:
        u = storage.publish_url(k, ttl)
        if not u:
            raise RuntimeError("storage cannot produce a public URL (set HH_PUBLIC_BASE_URL or S3 credentials)")
        return u

    if d.media_type == "reel":
        return client.create_reel(url(d.media_key), d.caption), {}
    if d.media_type == "image":
        return client.create_image(url(d.media_key), d.caption), {}
    children = []
    for k in d.media_keys or []:
        children.append(client.create_video_item(url(k)) if k.lower().endswith((".mp4", ".mov"))
                        else client.create_image(url(k), "", carousel_item=True))
    return client.create_carousel(children, d.caption), {"children": children}


def _mark_published(s: Session, d: Draft, st: Settings, client: InstagramClient, media_id: str | None, now: datetime) -> list[Outbound]:
    d.status, d.instagram_media_id, d.published_at, d.publish_error = "published", media_id, now, None
    d.permalink = client.permalink(media_id) if media_id else None
    audit(s, "system", "published", subject=str(d.code), detail={"media_id": media_id})
    link = d.permalink or "(link unavailable)"
    return _notify_approvers(st, f"Draft #{d.code} is LIVE on Instagram: {link}", d)


def _reconcile_published(client: InstagramClient, d: Draft) -> str | None:
    """Container says PUBLISHED but we lost the media id: find it by caption."""
    for m in client.recent_media(10):
        if (m.get("caption") or "").strip() == d.caption.strip():
            return m["id"]
    return None


# ----------------------------------------------------------------- one step
def advance(s: Session, d: Draft, st: Settings, client: InstagramClient, storage: Storage, now: datetime) -> list[Outbound]:
    t = get_tuning().publish
    try:
        if d.status == "approved":
            problems = gate(s, d, st, storage, now)
            if problems:
                return _fail(s, d, st, "; ".join(problems))
            if not _claim(s, d, now):
                return []
            audit(s, "system", "publish_started", subject=str(d.code))
        if d.container_id is None:
            d.container_id, d.publish_state = _create_containers(client, d, storage, t.media_url_ttl_minutes * 60)
            s.commit()  # persist the container id BEFORE anything else can go wrong
            return []
        status = client.container_status(d.container_id)
        if status.code == "PUBLISHED":
            return _mark_published(s, d, st, client, _reconcile_published(client, d), now)
        if status.code == "FINISHED":
            media_id = client.publish(d.container_id)
            return _mark_published(s, d, st, client, media_id, now)
        if status.code == "IN_PROGRESS":
            if d.publish_started_at and now - d.publish_started_at > timedelta(minutes=t.container_timeout_minutes):
                return _fail(s, d, st, "Instagram did not finish processing the media in time")
            d.next_attempt_at = now + timedelta(seconds=30)
            return []
        if status.code == "EXPIRED":  # re-create the container once
            d.container_id, d.publish_state = None, None
            if not _backoff(d, now, t.max_attempts):
                return _fail(s, d, st, "container expired repeatedly")
            return []
        return _fail(s, d, st, f"Instagram rejected the media ({status.code}: {status.detail or 'no detail'})")
    except GraphError as e:
        log.warning("publish step failed for #%s: %s", d.code, e)
        if e.token_problem:
            return _fail(s, d, st, "Instagram access token is invalid or expired - re-authorize the account")
        if e.transient and _backoff(d, now, t.max_attempts):
            return []
        return _fail(s, d, st, e.message)
    except Exception as e:  # noqa: BLE001
        log.exception("publish step crashed for #%s", d.code)
        if _backoff(d, now, t.max_attempts):
            return []
        return _fail(s, d, st, f"{type(e).__name__}: {e}")


def process_publishing(s: Session, st: Settings, client: InstagramClient | None = None, storage: Storage | None = None,
                       now: datetime | None = None) -> list[Outbound]:
    """Advance every due draft one step. Returns SMS to send."""
    now = now or utcnow()
    if kill_switch_on(s):
        return []
    if st.missing("instagram"):
        return []
    storage = storage or get_storage(st)
    client = client or InstagramClient(st, _token(s, st))
    out: list[Outbound] = []
    q = select(Draft).where(
        (Draft.status == "approved") & ((Draft.scheduled_for.is_(None)) | (Draft.scheduled_for <= now))
        | (Draft.status == "publishing") & ((Draft.next_attempt_at.is_(None)) | (Draft.next_attempt_at <= now))
    ).order_by(Draft.id)
    for d in s.scalars(q).all():
        out += advance(s, d, st, client, storage, now)
        s.commit()
    return out


# ----------------------------------------------------------------- token upkeep
def refresh_token_if_due(s: Session, st: Settings, client: InstagramClient | None = None, now: datetime | None = None) -> list[Outbound]:
    """Refresh the long-lived Instagram Login token weekly (valid 60 days)."""
    from hh.models import SystemFlag

    now = now or utcnow()
    if st.instagram_login_mode == "facebook" or st.missing("instagram") or not st.hh_secret_key:
        return []
    row = s.get(SystemFlag, "ig_token_refreshed_at") or SystemFlag(key="ig_token_refreshed_at", value="")
    if row.value and now - datetime.fromisoformat(row.value) < timedelta(days=7):
        return []
    client = client or InstagramClient(st, _token(s, st))
    try:
        new, expires = client.refresh_long_lived_token()
    except Exception as e:  # noqa: BLE001
        return staff_alert(st, f"Instagram token refresh failed ({e}). Re-authorize the account before it expires.")
    put_secret(s, st, "instagram_access_token", new)
    row.value = now.isoformat()
    s.add(row)
    audit(s, "system", "ig_token_refreshed", detail={"expires_in": expires})
    return []


# ----------------------------------------------------------------- SMS RETRY command
def _retry_cmd(s: Session, phone: str, code: int | None, rest: str, st: Settings, now) -> list[Outbound]:
    d = approvals.get_by_code(s, code) if code else None
    if d is None or d.status != "publish_failed":
        return [Outbound(phone, "Usage: RETRY <id> (only for drafts whose publishing failed).")]
    d.status, d.publish_attempts, d.container_id, d.publish_state, d.next_attempt_at = "approved", 0, None, None, None
    audit(s, approvals.approver_map(st).get(phone, phone), "publish_retry", subject=str(d.code))
    return [Outbound(phone, f"Draft #{d.code} queued for another publish attempt.")]


def _register() -> None:
    from hh import sms_router

    sms_router.EXTRA_COMMANDS["RETRY"] = (_retry_cmd, "approver")


_register()


# ----------------------------------------------------------------- scheduled task
def _scheduled_publish() -> None:
    from hh.sms import deliver, get_sender

    st = get_settings()
    with db.session_scope() as s:
        out = refresh_token_if_due(s, st) + process_publishing(s, st)
        sender = get_sender(st)
        for o in out:
            deliver(s, sender, o.to, o.body, o.related)


from hh import scheduler  # noqa: E402

scheduler.task(_scheduled_publish)
