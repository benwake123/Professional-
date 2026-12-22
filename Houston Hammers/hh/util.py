from __future__ import annotations

import re
import secrets
from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC, stored consistently


def normalize_phone(raw: str, default_country: str = "1") -> str | None:
    """Return E.164 (+15551234567) or None if it cannot be a phone number."""
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if raw.strip().startswith("+"):
        return f"+{digits}" if 8 <= len(digits) <= 15 else None
    if len(digits) == 10:
        return f"+{default_country}{digits}"
    if len(digits) == 11 and digits.startswith(default_country):
        return f"+{digits}"
    return None


def gen_secret(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)
