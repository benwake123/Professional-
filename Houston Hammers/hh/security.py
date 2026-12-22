from __future__ import annotations

import hmac

from fastapi import Header, HTTPException

from hh.config import get_settings


def require_admin(x_admin_token: str | None = Header(default=None)) -> str:
    expected = get_settings().hh_admin_token
    if not expected:
        raise HTTPException(503, "HH_ADMIN_TOKEN is not configured")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(401, "invalid admin token")
    return "admin"
