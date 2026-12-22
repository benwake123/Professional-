"""Configuration: secrets from credentials.env, tunables from config/settings.yaml."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = Path(os.environ.get("HH_CREDENTIALS_FILE", PROJECT_ROOT / "credentials.env"))
BRAND_FILE = Path(os.environ.get("HH_BRAND_FILE", PROJECT_ROOT / "config" / "brand.yaml"))
TUNING_FILE = Path(os.environ.get("HH_SETTINGS_FILE", PROJECT_ROOT / "config" / "settings.yaml"))


class Settings(BaseSettings):
    """Every account, login, key and ID. Values come from credentials.env."""

    model_config = SettingsConfigDict(env_file=str(CREDENTIALS_FILE), extra="ignore", case_sensitive=False)

    # App
    hh_env: str = "development"
    hh_public_base_url: str | None = None
    hh_secret_key: str | None = None
    hh_admin_token: str | None = None
    database_url: str = "sqlite:///data/hh.db"
    timezone: str = "America/Chicago"
    data_dir: str = "data"

    # Google
    google_service_account_file: str | None = None
    google_drive_root_folder_id: str | None = None
    google_shared_drive_id: str | None = None
    google_sheets_id: str | None = None

    # Twilio
    twilio_account_sid: str | None = None
    twilio_auth_token: str | None = None
    twilio_from_number: str | None = None
    approver_1_name: str | None = None
    approver_1_phone: str | None = None
    approver_2_name: str | None = None
    approver_2_phone: str | None = None
    escalation_phones: str | None = None

    # Meta / Instagram
    instagram_login_mode: str = "instagram"
    instagram_user_id: str | None = None
    instagram_access_token: str | None = None
    meta_app_id: str | None = None
    meta_app_secret: str | None = None
    meta_webhook_verify_token: str | None = None
    meta_graph_version: str = "v21.0"
    facebook_page_id: str | None = None

    # AI
    ai_provider: str = "none"
    openai_api_key: str | None = None
    openai_text_model: str | None = None
    openai_vision_model: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    ai_monthly_budget_usd: float = 20.0

    # Storage
    storage_backend: str = "local"
    s3_endpoint_url: str | None = None
    s3_bucket: str | None = None
    s3_region: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_public_base_url: str | None = None

    # Monitoring
    alert_email: str | None = None
    sentry_dsn: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _blank_is_unset(cls, data: Any) -> Any:
        """`KEY=` in the credentials file means "not provided yet"."""
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if not (isinstance(v, str) and v.strip() == "")}
        return data

    # ---- convenience -----------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.hh_env.lower() == "production"

    @property
    def approvers(self) -> list[tuple[str, str]]:
        out = []
        for name, phone in ((self.approver_1_name, self.approver_1_phone), (self.approver_2_name, self.approver_2_phone)):
            if phone:
                out.append((name or "Approver", phone))
        return out

    @property
    def escalation_numbers(self) -> list[str]:
        if self.escalation_phones:
            return [p.strip() for p in self.escalation_phones.split(",") if p.strip()]
        return [phone for _, phone in self.approvers]

    def has(self, *fields: str) -> bool:
        return all(getattr(self, f, None) for f in fields)

    def missing(self, group: str) -> list[str]:
        """Names of required credentials in `group` that are still blank."""
        return [f.upper() for f in FEATURE_GROUPS[group].required(self) if not getattr(self, f, None)]


class FeatureGroup(BaseModel):
    label: str
    week: int
    fields: list[str]
    # Extra fields required depending on a mode choice
    conditional: dict[str, list[str]] = Field(default_factory=dict)
    mode_field: str | None = None

    def required(self, s: Settings) -> list[str]:
        out = list(self.fields)
        if self.mode_field:
            out += self.conditional.get(str(getattr(s, self.mode_field)).lower(), [])
        return out


FEATURE_GROUPS: dict[str, FeatureGroup] = {
    "app": FeatureGroup(label="App basics", week=1, fields=["hh_public_base_url", "hh_secret_key", "hh_admin_token"]),
    "google": FeatureGroup(
        label="Google Drive / Sheets", week=2,
        fields=["google_service_account_file", "google_drive_root_folder_id"],
    ),
    "sheets": FeatureGroup(label="Google Sheets (staff data)", week=2, fields=["google_service_account_file", "google_sheets_id"]),
    "twilio": FeatureGroup(
        label="Twilio SMS", week=3,
        fields=["twilio_account_sid", "twilio_auth_token", "twilio_from_number", "approver_1_phone", "approver_2_phone"],
    ),
    "instagram": FeatureGroup(
        label="Instagram publishing", week=4,
        fields=["instagram_user_id", "instagram_access_token", "meta_app_id", "meta_app_secret"],
        mode_field="instagram_login_mode", conditional={"facebook": ["facebook_page_id"]},
    ),
    "meta_webhooks": FeatureGroup(label="Instagram comment webhooks", week=6, fields=["meta_webhook_verify_token", "meta_app_secret"]),
    "ai": FeatureGroup(
        label="AI provider (optional)", week=5, fields=[],
        mode_field="ai_provider",
        conditional={"openai": ["openai_api_key", "openai_text_model"], "gemini": ["gemini_api_key", "gemini_model"]},
    ),
    "storage": FeatureGroup(
        label="Public media storage", week=4, fields=[],
        mode_field="storage_backend",
        conditional={"s3": ["s3_bucket", "s3_access_key_id", "s3_secret_access_key"]},
    ),
}


# ---------------------------------------------------------------- tunables
class ApprovalTuning(BaseModel):
    required_approvals: int = 2
    expiry_hours: int = 24
    max_caption_chars: int = 2200
    purge_rejected_media: bool = True   # delete generated derivatives after rejection


class IngestTuning(BaseModel):
    incoming_folder: str = "Incoming Content"
    brand_folder: str = "Brand Assets"
    max_file_mb: int = 4096


class PublishTuning(BaseModel):
    max_per_day: int = 10
    container_timeout_minutes: int = 20
    max_attempts: int = 5
    media_url_ttl_minutes: int = 120
    sponsor_disclosure_terms: list[str] = ["#ad", "#sponsored", "paid partnership", "#partner"]


class RenderTuning(BaseModel):
    ffmpeg_path: str = ""            # blank = system ffmpeg, else the bundled imageio-ffmpeg
    reel_width: int = 1080
    reel_height: int = 1920
    fps: int = 30
    target_min_seconds: float = 15
    target_max_seconds: float = 30
    hard_max_seconds: float = 60
    pre_roll: float = 1.0
    post_roll: float = 1.0
    crf: int = 20


class AiTuning(BaseModel):
    # USD per million tokens. Defaults are PLACEHOLDERS: update from your provider's price page.
    price_in_per_million: float = 2.0
    price_out_per_million: float = 10.0
    max_output_tokens: int = 400


class AutoDraftTuning(BaseModel):
    game_day: bool = False
    game_day_hours_before: int = 24
    match_result: bool = False


class CommentTuning(BaseModel):
    mode: str = "shadow"                 # shadow = log what WOULD be sent; live = actually reply
    auto_reply_threshold: float = 0.90
    max_auto_replies_per_hour: int = 20
    max_game_data_age_days: int = 14
    engagement_replies: bool = False     # optional replies to compliments
    engagement_every_n: int = 3
    engagement_templates: list[str] = ["Thanks for the support! \U0001F528", "Appreciate you! See you at the next one!",
                                       "Hammer time! Thanks for the love \U0001F64C"]
    escalation_reminder_hours: int = 6
    extra_sensitive_keywords: dict[str, list[str]] = {}   # category -> extra keywords


class HighlightTuning(BaseModel):
    analyze_categories: list[str] = ["Match Footage", "Practice"]
    analysis_fps: float = 4.0
    pre_roll: float = 1.5
    post_roll: float = 3.0
    min_clip: float = 6.0
    max_clip: float = 40.0
    rally_max_gap: float = 2.0
    rally_min_hits: int = 3
    overlap_iou: float = 0.3
    max_candidates: int = 20
    top_k: int = 5
    min_gap_seconds: float = 15.0
    auto_threshold: float = 80.0
    shortlist_threshold: float = 65.0
    min_confidence: float = 0.5
    auto_draft: bool = False        # enqueue Reel renders for top-ranked clips automatically
    # --- Week 8: AI evaluation (needs AI_PROVIDER + a vision-capable model)
    ai_eval: bool = True            # run automatically after analysis when AI is configured
    ai_top_n: int = 10              # only the best N rule-ranked clips are sent to the model
    ai_frames: int = 8
    ai_frame_width: int = 512
    ai_min_confidence: float = 0.6  # below this the clip goes to human review regardless of score
    hybrid_rules_weight: float = 0.40
    hybrid_ai_weight: float = 0.60
    sponsor_categories: list[str] = ["Sponsorships"]


class LearningTuning(BaseModel):
    min_labeled: int = 30
    min_per_class: int = 5
    test_fraction: float = 0.3
    l2: float = 1.0
    use_model: bool = False         # re-order candidates by predicted approval once a validated model is active
    rank_boost: float = 10.0        # max rank adjustment (points)
    min_auc: float = 0.60
    precision_k: int = 5


class DmTuning(BaseModel):
    enabled: bool = False           # optional module: needs instagram_business_manage_messages
    window_hours: int = 24          # Meta only allows replies shortly after the user's last message
    retention_days: int = 30        # message text is erased after this
    max_reply_chars: int = 1000


class Tuning(BaseModel):
    dm: DmTuning = DmTuning()
    learning: LearningTuning = LearningTuning()
    highlights: HighlightTuning = HighlightTuning()
    comments: CommentTuning = CommentTuning()
    render: RenderTuning = RenderTuning()
    ai: AiTuning = AiTuning()
    auto_drafts: AutoDraftTuning = AutoDraftTuning()
    publish: PublishTuning = PublishTuning()
    approval: ApprovalTuning = ApprovalTuning()
    ingest: IngestTuning = IngestTuning()
    kill_switch_default: bool = False


def load_tuning(path: Path | None = None) -> Tuning:
    path = path or TUNING_FILE
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        return Tuning.model_validate(data)
    return Tuning()


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_tuning() -> Tuning:
    return load_tuning()
