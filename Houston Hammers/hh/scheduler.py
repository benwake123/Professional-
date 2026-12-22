"""Periodic housekeeping run by the worker loop (and `python -m hh tick`)."""
from __future__ import annotations

import logging
from typing import Callable

from hh import approvals, db
from hh.config import get_settings
from hh.sms import deliver, get_sender

log = logging.getLogger(__name__)
TASKS: list[Callable[[], None]] = []


def task(fn: Callable[[], None]) -> Callable[[], None]:
    TASKS.append(fn)
    return fn


@task
def expire_drafts() -> None:
    st = get_settings()
    with db.session_scope() as s:
        res = approvals.expire_due(s, st)
        sender = get_sender(st)
        for o in res.outbound:
            deliver(s, sender, o.to, o.body, o.related)


def tick() -> None:
    for fn in TASKS:
        try:
            fn()
        except Exception:  # noqa: BLE001
            log.exception("scheduled task %s failed", fn.__name__)


@task
def retention_cleanup() -> None:
    """Daily: drop old SMS bodies and finished jobs (originals and decisions are kept)."""
    from datetime import datetime, timedelta

    from sqlalchemy import delete

    from hh.models import Job, SmsMessage, SystemFlag
    from hh.util import utcnow

    now = utcnow()
    with db.session_scope() as s:
        row = s.get(SystemFlag, "retention_last_run") or SystemFlag(key="retention_last_run", value="")
        if row.value and now - datetime.fromisoformat(row.value) < timedelta(hours=24):
            return
        for m in s.query(SmsMessage).filter(SmsMessage.at < now - timedelta(days=90), SmsMessage.body != "").all():
            m.body = ""
        s.execute(delete(Job).where(Job.status == "done", Job.finished_at < now - timedelta(days=30)))
        row.value = now.isoformat()
        s.add(row)
