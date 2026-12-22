"""Database tables. New weeks append tables; `initdb` uses create_all so
deploying a later commit simply adds its new tables."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from hh.util import utcnow


class Base(DeclarativeBase):
    pass


class AuditLog(Base):
    """Append-only record of who/what did what (decisions, publishes, config changes)."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(120), index=True)
    subject: Mapped[str | None] = mapped_column(String(200), nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class SystemFlag(Base):
    """Key/value switches, e.g. the emergency kill switch."""
    __tablename__ = "system_flags"
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


# ============================================================ Week 2 tables
class SourceAsset(Base):
    """An uploaded file from the Shared Drive. Originals are never modified."""
    __tablename__ = "source_assets"
    __table_args__ = (UniqueConstraint("drive_file_id", "revision", name="uq_asset_file_rev"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    drive_file_id: Mapped[str] = mapped_column(String(120), index=True)
    revision: Mapped[str] = mapped_column(String(120))
    name: Mapped[str] = mapped_column(String(300))
    drive_path: Mapped[str] = mapped_column(String(600), default="")
    category: Mapped[str] = mapped_column(String(80), default="Uncategorized", index=True)
    kind: Mapped[str] = mapped_column(String(20), default="other")  # video | image | other
    mime_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    storage_key: Mapped[str | None] = mapped_column(String(400), nullable=True)
    # new | stored | duplicate | invalid | ready
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    status_reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # unknown | cleared | restricted  (unknown/restricted never auto-publish)
    rights_status: Mapped[str] = mapped_column(String(20), default="unknown")
    event_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    opponent: Mapped[str | None] = mapped_column(String(120), nullable=True)
    players: Mapped[list | None] = mapped_column(JSON, nullable=True)
    sponsor: Mapped[str | None] = mapped_column(String(120), nullable=True)
    extra: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class BrandAsset(Base):
    """Logos, fonts, templates and licensed music from the Brand Assets folder."""
    __tablename__ = "brand_assets"
    __table_args__ = (UniqueConstraint("drive_file_id", name="uq_brand_file"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    drive_file_id: Mapped[str] = mapped_column(String(120))
    revision: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(40))  # Logos | Fonts | Templates | Licensed Music
    name: Mapped[str] = mapped_column(String(300))
    storage_key: Mapped[str] = mapped_column(String(400))
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class Job(Base):
    """Durable job queue (no Redis required)."""
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(String(80), index=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    dedupe_key: Mapped[str | None] = mapped_column(String(200), unique=True, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)  # queued|running|done|failed
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    run_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Game(Base):
    __tablename__ = "games"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(200), unique=True)  # from Sheet or date+opponent
    starts_at: Mapped[datetime] = mapped_column(DateTime, index=True)  # naive UTC
    timezone: Mapped[str] = mapped_column(String(60), default="America/Chicago")
    opponent: Mapped[str] = mapped_column(String(120))
    venue: Mapped[str | None] = mapped_column(String(200), nullable=True)
    ticket_url: Mapped[str | None] = mapped_column(String(400), nullable=True)
    broadcast_info: Mapped[str | None] = mapped_column(String(300), nullable=True)
    result: Mapped[str | None] = mapped_column(String(120), nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    verified_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Player(Base):
    __tablename__ = "players"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    number: Mapped[str | None] = mapped_column(String(10), nullable=True)
    position: Mapped[str | None] = mapped_column(String(60), nullable=True)
    instagram_handle: Mapped[str | None] = mapped_column(String(80), nullable=True)
    bio: Mapped[str | None] = mapped_column(Text, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class Sponsor(Base):
    __tablename__ = "sponsors"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    tier: Mapped[str | None] = mapped_column(String(60), nullable=True)
    instagram_handle: Mapped[str | None] = mapped_column(String(80), nullable=True)
    obligations: Mapped[str | None] = mapped_column(Text, nullable=True)
    disclosure_text: Mapped[str | None] = mapped_column(String(200), nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class Faq(Base):
    __tablename__ = "faqs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    intent: Mapped[str] = mapped_column(String(80), unique=True)  # e.g. next_game, tickets, venue
    question: Mapped[str] = mapped_column(String(300))
    answer: Mapped[str] = mapped_column(Text)  # may contain {next_game_date} style placeholders (Week 6)
    keywords: Mapped[str] = mapped_column(String(400), default="")
    owner: Mapped[str | None] = mapped_column(String(120), nullable=True)
    verified_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    max_age_days: Mapped[int] = mapped_column(Integer, default=30)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


# ============================================================ Week 3 tables
class Draft(Base):
    """A proposed post awaiting (or finished with) two-person approval."""
    __tablename__ = "drafts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    template: Mapped[str] = mapped_column(String(60), default="manual")
    media_type: Mapped[str] = mapped_column(String(20), default="reel")  # reel | image | carousel
    caption: Mapped[str] = mapped_column(Text, default="")
    media_key: Mapped[str | None] = mapped_column(String(400), nullable=True)  # rendered preview/media
    revision: Mapped[int] = mapped_column(Integer, default=1)
    # pending | held | approved | rejected | expired  (Week 4 adds publishing states)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    preview_token: Mapped[str] = mapped_column(String(80))
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    features: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    decision_reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    instagram_media_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # --- Week 4: publishing
    media_keys: Mapped[list | None] = mapped_column(JSON, nullable=True)  # carousel items
    container_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    publish_state: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    publish_attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    publish_started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    permalink: Mapped[str | None] = mapped_column(String(300), nullable=True)
    publish_error: Mapped[str | None] = mapped_column(String(500), nullable=True)

    @property
    def code(self) -> int:
        """Short ID used in text messages (APPROVE 1042)."""
        return 1000 + self.id


class DraftRevision(Base):
    __tablename__ = "draft_revisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    draft_id: Mapped[int] = mapped_column(Integer, index=True)
    revision: Mapped[int] = mapped_column(Integer)
    caption: Mapped[str] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(80))
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Approval(Base):
    """One approver's decision on one revision. Edits create a new revision, so
    old approvals stop counting automatically."""
    __tablename__ = "approvals"
    __table_args__ = (UniqueConstraint("draft_id", "revision", "approver_phone", name="uq_approval"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    draft_id: Mapped[int] = mapped_column(Integer, index=True)
    revision: Mapped[int] = mapped_column(Integer)
    approver_phone: Mapped[str] = mapped_column(String(20))
    approver_name: Mapped[str] = mapped_column(String(80))
    decision: Mapped[str] = mapped_column(String(10))  # approve | reject
    raw_text: Mapped[str | None] = mapped_column(String(500), nullable=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class SmsMessage(Base):
    __tablename__ = "sms_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    direction: Mapped[str] = mapped_column(String(3))  # in | out
    phone: Mapped[str] = mapped_column(String(20))
    body: Mapped[str] = mapped_column(Text)
    twilio_sid: Mapped[str | None] = mapped_column(String(60), unique=True, nullable=True)
    related: Mapped[str | None] = mapped_column(String(60), nullable=True)  # e.g. "draft:1042"
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# ============================================================ Week 5 tables
class AiUsage(Base):
    """Every model call is logged so spend can be capped and audited."""
    __tablename__ = "ai_usage"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    provider: Mapped[str] = mapped_column(String(20))
    model: Mapped[str] = mapped_column(String(80))
    purpose: Mapped[str] = mapped_column(String(60))
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


# ============================================================ Week 6 tables
class Comment(Base):
    __tablename__ = "comments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ig_comment_id: Mapped[str] = mapped_column(String(80), unique=True)
    media_id: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    parent_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    author_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    username: Mapped[str | None] = mapped_column(String(120), nullable=True)
    text: Mapped[str] = mapped_column(Text, default="")
    received_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    intent: Mapped[str | None] = mapped_column(String(60), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    category: Mapped[str | None] = mapped_column(String(40), nullable=True)  # sensitive category
    # new | auto_replied | shadow_replied | escalated | ignored | spam | staff_replied | failed
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    reply_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    reply_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    handled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Escalation(Base):
    """A conversation a human must answer. Referenced in SMS as an inquiry ID."""
    __tablename__ = "escalations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(10), default="comment")  # comment | dm
    ref_id: Mapped[str] = mapped_column(String(80))       # IG comment id, or IG-scoped user id for DMs
    username: Mapped[str | None] = mapped_column(String(120), nullable=True)
    text: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(40), default="unknown")
    post_context: Mapped[str | None] = mapped_column(String(300), nullable=True)
    status: Mapped[str] = mapped_column(String(10), default="open", index=True)  # open | replying | replied | closed
    claimed_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    reply_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    replied_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reminded_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_user_message_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)  # DM response-window clock

    @property
    def code(self) -> int:
        return 2000 + self.id


# ============================================================ Week 7 tables
class Candidate(Base):
    """A proposed highlight window inside a source video, with its features.
    Kept (with outcomes) so later weeks can learn from approvals."""
    __tablename__ = "candidates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(Integer, index=True)
    start: Mapped[float] = mapped_column(Float)
    end: Mapped[float] = mapped_column(Float)
    s_rules: Mapped[float] = mapped_column(Float, default=0.0)
    s_ai: Mapped[float | None] = mapped_column(Float, nullable=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)  # final: hybrid if AI scored else rules
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # new | auto_draft | shortlist | skipped | needs_review | drafted
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    reasons: Mapped[list | None] = mapped_column(JSON, nullable=True)
    features: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    ai: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    draft_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    # Direct human verdict from review sheets (1 = good highlight, 0 = not). Takes precedence over draft outcomes.
    label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label_source: Mapped[str | None] = mapped_column(String(60), nullable=True)


# ============================================================ Week 8 tables
class ModelArtifact(Base):
    """A trained approval-prediction model (logistic regression weights + validation metrics)."""
    __tablename__ = "model_artifacts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(60), default="approval_lr")
    trained_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    payload: Mapped[dict] = mapped_column(JSON)       # weights, means, stds, feature names
    metrics: Mapped[dict] = mapped_column(JSON)
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    n_test: Mapped[int] = mapped_column(Integer, default=0)


class PostMetrics(Base):
    """Instagram insights for a published post at fixed ages (24h, 72h)."""
    __tablename__ = "post_metrics"
    __table_args__ = (UniqueConstraint("draft_id", "checkpoint_hours", name="uq_metrics_checkpoint"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    draft_id: Mapped[int] = mapped_column(Integer, index=True)
    checkpoint_hours: Mapped[int] = mapped_column(Integer)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    reach: Mapped[int | None] = mapped_column(Integer, nullable=True)
    likes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shares: Mapped[int | None] = mapped_column(Integer, nullable=True)
    saves: Mapped[int | None] = mapped_column(Integer, nullable=True)
    views: Mapped[int | None] = mapped_column(Integer, nullable=True)
    engagement_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw: Mapped[dict | None] = mapped_column(JSON, nullable=True)


# ============================================================ Week 9 tables
class DmMessage(Base):
    """Incoming Instagram direct messages (optional module). Text is purged after the retention period."""
    __tablename__ = "dm_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mid: Mapped[str] = mapped_column(String(120), unique=True)
    sender_id: Mapped[str] = mapped_column(String(80), index=True)
    text: Mapped[str] = mapped_column(Text, default="")
    received_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    intent: Mapped[str | None] = mapped_column(String(60), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="new")  # new|shadow_replied|auto_replied|escalated|ignored|spam|failed
    reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    reply_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    escalation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
