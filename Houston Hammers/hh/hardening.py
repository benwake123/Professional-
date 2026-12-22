"""Security hardening: log redaction, rate limiting, security headers, production checks."""
from __future__ import annotations

import logging
import re
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from hh.config import Settings

SECRET_FIELDS = ("hh_secret_key", "hh_admin_token", "twilio_auth_token", "instagram_access_token", "meta_app_secret",
                 "meta_webhook_verify_token", "openai_api_key", "gemini_api_key", "s3_secret_access_key")
PATTERNS = [(re.compile(r"(access_token|api_key|key|token|sig|signature)=([^&\s\"']+)", re.I), r"\1=***"),
            (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.I), r"\1***"),
            (re.compile(r"\+\d{7,14}"), lambda m: m.group(0)[:-4].replace(m.group(0)[1:-4], "*" * len(m.group(0)[1:-4])) + m.group(0)[-4:])]


class RedactingFilter(logging.Filter):
    """Masks configured secrets, URL tokens and phone numbers in every log line."""

    def __init__(self, st: Settings | None = None):
        super().__init__()
        self.secrets = [v for f in SECRET_FIELDS if st and (v := getattr(st, f, None)) and len(str(v)) >= 6]

    def redact(self, text: str) -> str:
        for sec in self.secrets:
            text = text.replace(str(sec), "***")
        for pat, repl in PATTERNS:
            text = pat.sub(repl, text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = self.redact(record.getMessage())
            record.args = ()
        except Exception:  # noqa: BLE001
            pass
        return True


def install_log_protection(st: Settings | None = None) -> None:
    """httpx logs full request URLs (including ?access_token=) at INFO: silence it and redact everything else."""
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    f = RedactingFilter(st)
    for h in logging.getLogger().handlers:
        if not any(isinstance(x, RedactingFilter) for x in h.filters):
            h.addFilter(f)


class RateLimiter:
    """Sliding-window limiter, per client key (in-memory; fine for a single instance)."""

    def __init__(self, limit: int, per_seconds: float):
        self.limit, self.per = limit, per_seconds
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        q = self.hits[key]
        while q and now - q[0] > self.per:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


class SecurityMiddleware(BaseHTTPMiddleware):
    """Security headers on every response; rate limits on admin/preview paths."""

    def __init__(self, app, admin_limit: int = 30, preview_limit: int = 60):
        super().__init__(app)
        self.admin = RateLimiter(admin_limit, 60)
        self.preview = RateLimiter(preview_limit, 60)

    async def dispatch(self, request: Request, call_next):
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
        path = request.url.path
        if path.startswith("/admin") and not self.admin.allow(ip):
            return JSONResponse({"detail": "too many requests"}, status_code=429)
        if path.startswith("/preview") and not self.preview.allow(ip):
            return JSONResponse({"detail": "too many requests"}, status_code=429)
        resp = await call_next(request)
        resp.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                             "Cache-Control": resp.headers.get("Cache-Control", "no-store"),
                             "Strict-Transport-Security": "max-age=31536000; includeSubDomains"})
        return resp


def production_problems(st: Settings) -> list[str]:
    """Things that must be true before running with real accounts."""
    p: list[str] = []
    if not st.hh_secret_key or len(st.hh_secret_key) < 24:
        p.append("HH_SECRET_KEY missing or shorter than 24 characters (python -m hh gen-secret)")
    if not st.hh_admin_token or len(st.hh_admin_token) < 24:
        p.append("HH_ADMIN_TOKEN missing or shorter than 24 characters")
    if not st.hh_public_base_url or not st.hh_public_base_url.startswith("https://"):
        p.append("HH_PUBLIC_BASE_URL must be an https:// URL (Twilio/Meta webhooks and Instagram media fetches need it)")
    if st.database_url.startswith("sqlite"):
        p.append("DATABASE_URL is SQLite; use PostgreSQL in production (SQLite is fine for a single small instance with a persistent disk)")
    if st.storage_backend.lower() == "local":
        p.append("STORAGE_BACKEND=local: files vanish on serverless hosts; use s3 or a persistent disk")
    if len(st.approvers) < 2:
        p.append("fewer than two approver phone numbers: nothing can ever reach the two-approval requirement")
    if st.twilio_auth_token is None:
        p.append("TWILIO_AUTH_TOKEN missing: SMS webhooks will be refused")
    if st.meta_app_secret is None:
        p.append("META_APP_SECRET missing: Instagram webhooks will be refused")
    return p
