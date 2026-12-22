"""Encrypted storage for secrets the app itself must rotate (e.g. refreshed
Instagram tokens). Encrypted with a key derived from HH_SECRET_KEY."""
from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from hh.config import Settings
from hh.models import SystemFlag


def _fernet(st: Settings) -> Fernet:
    if not st.hh_secret_key:
        raise RuntimeError("HH_SECRET_KEY is required to store secrets")
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(st.hh_secret_key.encode()).digest()))


def put_secret(s: Session, st: Settings, name: str, value: str) -> None:
    row = s.get(SystemFlag, f"secret:{name}") or SystemFlag(key=f"secret:{name}")
    row.value = _fernet(st).encrypt(value.encode()).decode()
    s.add(row)
    s.flush()


def get_secret(s: Session, st: Settings, name: str) -> str | None:
    row = s.get(SystemFlag, f"secret:{name}")
    if not row or not st.hh_secret_key:
        return None
    try:
        return _fernet(st).decrypt(row.value.encode()).decode()
    except InvalidToken:
        return None
