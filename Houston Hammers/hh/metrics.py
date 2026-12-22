"""Post performance: Instagram insights at 24h and 72h, normalised by reach.

Needs the `instagram_business_manage_insights` permission. Engagement is
compared *within* template/format groups; with small samples, treat differences
as anecdotes, not evidence (selection bias: we only post what was approved)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from statistics import mean, median

from sqlalchemy import select
from sqlalchemy.orm import Session

from hh import scheduler
from hh.config import Settings, get_settings
from hh.instagram import GraphError, InstagramClient
from hh.models import Draft, PostMetrics
from hh.util import utcnow

log = logging.getLogger(__name__)
CHECKPOINTS = (24, 72)
METRIC_SETS = (["reach", "likes", "comments", "shares", "saved", "views"], ["reach", "likes", "comments", "shares", "saved"], ["reach"])


def insights(client: InstagramClient, media_id: str) -> dict[str, int]:
    last: GraphError | None = None
    for metrics in METRIC_SETS:   # metric availability differs by media type / API version
        try:
            d = client._call("GET", f"{media_id}/insights", metric=",".join(metrics))
            return {m["name"]: int((m.get("values") or [{}])[0].get("value", m.get("total_value", {}).get("value", 0)) or 0) for m in d.get("data", [])}
        except GraphError as e:
            last = e
            if e.code != 100:
                break
    raise last or RuntimeError("no insights")


def engagement_rate(m: dict[str, int]) -> float | None:
    reach = m.get("reach") or 0
    return round((m.get("likes", 0) + m.get("comments", 0) + m.get("shares", 0) + m.get("saved", 0)) / reach, 4) if reach else None


def fetch_due(s: Session, st: Settings, client: InstagramClient | None = None, now: datetime | None = None) -> int:
    now = now or utcnow()
    if st.missing("instagram"):
        return 0
    if client is None:
        from hh.publisher import _token

        client = InstagramClient(st, _token(s, st))
    n = 0
    for d in s.scalars(select(Draft).where(Draft.status == "published", Draft.instagram_media_id.is_not(None),
                                           Draft.published_at >= now - timedelta(days=10))):
        for cp in CHECKPOINTS:
            if now - d.published_at < timedelta(hours=cp):
                continue
            if s.scalar(select(PostMetrics.id).where(PostMetrics.draft_id == d.id, PostMetrics.checkpoint_hours == cp)):
                continue
            try:
                m = insights(client, d.instagram_media_id)
            except Exception as e:  # noqa: BLE001
                log.warning("insights failed for #%s: %s", d.code, e)
                continue
            s.add(PostMetrics(draft_id=d.id, checkpoint_hours=cp, reach=m.get("reach"), likes=m.get("likes"), comments=m.get("comments"),
                              shares=m.get("shares"), saves=m.get("saved"), views=m.get("views"), engagement_rate=engagement_rate(m), raw=m))
            n += 1
    return n


def engagement_report(s: Session, checkpoint: int = 72) -> dict:
    groups: dict[str, list[tuple[float, int]]] = {}
    for pm, d in s.execute(select(PostMetrics, Draft).join(Draft, Draft.id == PostMetrics.draft_id).where(PostMetrics.checkpoint_hours == checkpoint)):
        if pm.engagement_rate is not None:
            groups.setdefault(f"{d.template}/{d.media_type}", []).append((pm.engagement_rate, pm.reach or 0))
    return {"checkpoint_hours": checkpoint,
            "groups": {k: {"n": len(v), "mean_engagement_rate": round(mean(x for x, _ in v), 4), "median_reach": int(median(r for _, r in v)),
                           "reliable": len(v) >= 10} for k, v in groups.items()},
            "caveat": "Only approved posts are published (selection bias); groups with n < 10 are not reliable."}


@scheduler.task
def collect_post_metrics() -> None:
    from hh import db

    st = get_settings()
    with db.session_scope() as s:
        fetch_due(s, st)
