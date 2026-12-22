"""Small durable job queue backed by the database (no Redis needed).

Handlers are registered by type. A job is claimed atomically, retried with
exponential backoff, and marked failed after `max_attempts`."""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Callable

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from hh import db
from hh.models import Job
from hh.util import utcnow

log = logging.getLogger(__name__)
Handler = Callable[[dict], None]
_HANDLERS: dict[str, Handler] = {}
STALE_AFTER = timedelta(minutes=30)


def register(job_type: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        _HANDLERS[job_type] = fn
        return fn
    return deco


def enqueue(s: Session, job_type: str, payload: dict | None = None, *, dedupe_key: str | None = None,
            run_at=None, max_attempts: int = 3) -> Job | None:
    """Add a job. Returns None when `dedupe_key` already exists."""
    if dedupe_key and s.scalar(select(Job).where(Job.dedupe_key == dedupe_key)):
        return None
    job = Job(type=job_type, payload=payload or {}, dedupe_key=dedupe_key,
              run_at=run_at or utcnow(), max_attempts=max_attempts)
    try:
        with s.begin_nested():
            s.add(job)
            s.flush()
    except IntegrityError:
        return None
    return job


def claim_next(s: Session) -> Job | None:
    now = utcnow()
    # Recover jobs whose worker died mid-run.
    s.execute(update(Job).where(Job.status == "running", Job.locked_at < now - STALE_AFTER)
              .values(status="queued", locked_at=None))
    s.flush()
    for cand in s.scalars(select(Job).where(Job.status == "queued", Job.run_at <= now).order_by(Job.run_at, Job.id).limit(5)):
        res = s.execute(update(Job).where(Job.id == cand.id, Job.status == "queued")
                        .values(status="running", locked_at=now, attempts=Job.attempts + 1))
        if res.rowcount == 1:
            s.refresh(cand)
            return cand
    return None


def run_one() -> bool:
    """Run a single job. Returns False if the queue was empty."""
    with db.session_scope() as s:
        job = claim_next(s)
        if job is None:
            return False
        jid, jtype, payload = job.id, job.type, dict(job.payload or {})
    handler = _HANDLERS.get(jtype)
    err: str | None = None
    try:
        if handler is None:
            raise RuntimeError(f"no handler registered for job type {jtype!r}")
        handler(payload)
    except Exception as e:  # noqa: BLE001
        log.exception("job %s (%s) failed", jid, jtype)
        err = f"{type(e).__name__}: {e}"[:1000]
    with db.session_scope() as s:
        job = s.get(Job, jid)
        if err is None:
            job.status, job.finished_at, job.last_error = "done", utcnow(), None
        else:
            job.last_error = err
            if job.attempts >= job.max_attempts:
                job.status, job.finished_at = "failed", utcnow()
            else:
                job.status = "queued"
                job.run_at = utcnow() + timedelta(seconds=30 * 2 ** (job.attempts - 1))
                job.locked_at = None
    return True


def run_until_empty(limit: int = 1000) -> int:
    n = 0
    while n < limit and run_one():
        n += 1
    return n
