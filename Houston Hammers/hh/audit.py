from __future__ import annotations

from sqlalchemy.orm import Session

from hh.models import AuditLog


def audit(s: Session, actor: str, action: str, subject: str | None = None, detail: dict | None = None) -> None:
    s.add(AuditLog(actor=actor, action=action, subject=subject, detail=detail))
