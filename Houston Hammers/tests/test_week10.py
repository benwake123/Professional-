import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from hh import approvals, backup, config, dashboard_data as dd, db
from hh.api.app import create_app
from hh.config import Settings
from hh.hardening import RateLimiter, RedactingFilter, production_problems
from hh.models import Base, Draft
from hh.sms_router import handle_inbound

A, B = "+17135550001", "+17135550002"


def prod(**kw):
    base = dict(hh_env="production", hh_secret_key="s" * 32, hh_admin_token="a" * 32, hh_public_base_url="https://hh.example.com",
                database_url="postgresql+psycopg://x/y", storage_backend="s3", approver_1_phone=A, approver_2_phone=B,
                twilio_auth_token="t", meta_app_secret="m")
    base.update(kw)
    return Settings(_env_file=None, **base)


def test_production_checks():
    assert production_problems(prod()) == []
    probs = " ".join(production_problems(Settings(_env_file=None, hh_env="production")))
    for needle in ("HH_SECRET_KEY", "HH_ADMIN_TOKEN", "https://", "SQLite", "two approver", "TWILIO_AUTH_TOKEN", "META_APP_SECRET"):
        assert needle in probs
    assert any("https://" in p for p in production_problems(prod(hh_public_base_url="http://x")))


def test_app_refuses_to_start_in_production_when_misconfigured(engine, monkeypatch):
    import hh.api.app as appmod
    monkeypatch.setattr(appmod, "get_settings", lambda: prod(hh_admin_token=None))
    with pytest.raises(RuntimeError, match="Refusing to start"):
        with TestClient(appmod.create_app()):
            pass


def test_docs_disabled_and_headers_in_production(engine, monkeypatch):
    import hh.api.app as appmod
    monkeypatch.setattr(appmod, "get_settings", lambda: prod())
    with TestClient(appmod.create_app()) as c:
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
        r = c.get("/healthz")
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"


def test_rate_limiter_and_admin_throttle(engine, monkeypatch):
    rl = RateLimiter(3, 60)
    assert [rl.allow("ip", t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert rl.allow("ip", 100)                                                  # window slid
    import hh.api.app as appmod, hh.security as sec
    st = Settings(_env_file=None, hh_admin_token="x" * 30)
    monkeypatch.setattr(appmod, "get_settings", lambda: st)
    monkeypatch.setattr(sec, "get_settings", lambda: st)
    with TestClient(appmod.create_app()) as c:
        codes = [c.get("/admin/preflight", headers={"x-admin-token": "wrong"}).status_code for _ in range(35)]
    assert codes[0] == 401 and codes[-1] == 429                                  # brute force is throttled


def test_log_redaction(caplog):
    st = Settings(_env_file=None, instagram_access_token="IGQVJsupersecrettoken123", twilio_auth_token="twiliosecret999")
    f = RedactingFilter(st)
    rec = logging.LogRecord("x", logging.INFO, "", 0,
                            "GET https://graph.instagram.com/v21.0/me?access_token=IGQVJsupersecrettoken123&fields=id for +17135550142 key twiliosecret999", (), None)
    f.filter(rec)
    out = rec.getMessage()
    assert "supersecret" not in out and "twiliosecret" not in out and "+17135550142" not in out and out.count("***") >= 2
    assert out.endswith("***") and "0142" in out                                     # phone keeps last 4


def test_httpx_request_logging_is_silenced():
    from hh.hardening import install_log_protection
    install_log_protection(None)
    assert logging.getLogger("httpx").level >= logging.WARNING


def test_sqlite_backup_and_restore(tmp_path):
    url = f"sqlite:///{tmp_path}/live.db"
    st = Settings(_env_file=None, database_url=url)
    e = db.make_engine(url)
    Base.metadata.create_all(e)
    with sessionmaker(e)() as s:
        s.add(Draft(status="pending", preview_token="t", expires_at=datetime(2030, 1, 1), caption="precious"))
        s.commit()
    out = backup.backup(st, tmp_path / "b")
    with sessionmaker(e)() as s:
        s.query(Draft).delete()
        s.commit()
    e.dispose()
    backup.restore(st, out)
    e2 = create_engine(url)
    with sessionmaker(e2)() as s:
        assert s.scalar(select(Draft)).caption == "precious"
    bad = tmp_path / "bad.sqlite3"
    bad.write_bytes(b"not a database" * 100)
    with pytest.raises(Exception):
        backup.restore(st, bad)


def test_kpis(session):
    now = datetime.utcnow()
    session.add_all([Draft(status="published", preview_token="t", expires_at=now, created_at=now - timedelta(minutes=30), decided_at=now,
                           instagram_media_id="M1", published_at=now),
                     Draft(status="rejected", preview_token="t", expires_at=now, created_at=now - timedelta(minutes=10), decided_at=now),
                     Draft(status="publish_failed", preview_token="t", expires_at=now, created_at=now, decided_at=now)])
    session.commit()
    k = dd.kpis(session)
    assert k["approval_rate"] == round(2 / 3, 3) and k["publish_success_rate"] == 0.5 and k["duplicate_posts"] == 0


def test_retention_cleanup(session, monkeypatch):
    from hh import scheduler
    from hh.models import Job, SmsMessage
    session.add_all([SmsMessage(direction="out", phone="+1", body="old", at=datetime.utcnow() - timedelta(days=100)),
                     SmsMessage(direction="out", phone="+1", body="new"),
                     Job(type="x", status="done", finished_at=datetime.utcnow() - timedelta(days=40))])
    session.commit()
    scheduler.retention_cleanup()
    session.expire_all()
    assert sorted(m.body for m in session.scalars(select(SmsMessage))) == ["", "new"] and session.query(Job).count() == 0


# ----------------------------------------------------------------- concurrency: simultaneous approver replies
def test_simultaneous_approve_and_reject_yield_one_outcome(tmp_path):
    url = f"sqlite:///{tmp_path}/race.db"
    e = db.make_engine(url)
    Base.metadata.create_all(e)
    Session = sessionmaker(e, expire_on_commit=False)
    st = Settings(_env_file=None, approver_1_name="Ann", approver_1_phone=A, approver_2_name="Bo", approver_2_phone=B)
    for trial in range(15):
        with Session() as s:
            d = approvals.create_draft(s, caption=f"c{trial}", media_key=None)
            s.commit()
            code = d.code
        with Session() as s:
            handle_inbound(s, A, f"APPROVE {code}", st)
            s.commit()
        results = []
        barrier = threading.Barrier(2)

        def reply(phone, text):
            with Session() as s:
                barrier.wait()
                for attempt in range(5):
                    try:
                        out = handle_inbound(s, phone, text, st)
                        s.commit()
                        results.append((text.split()[0], out))
                        return
                    except Exception:  # sqlite writer lock contention: retry like a webhook retry would
                        s.rollback()
        ts = [threading.Thread(target=reply, args=(B, f"APPROVE {code}")), threading.Thread(target=reply, args=(A, f"REJECT {code} no"))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        with Session() as s:
            d = s.get(Draft, code - 1000)
            assert d.status in ("approved", "rejected")                       # exactly one terminal state, never both
            finals = [o for _, outs in results for o in outs if "APPROVED" in o.body or "REJECTED" in o.body]
            assert len({("APPROVED" in o.body) for o in finals}) <= 1          # nobody was told two different outcomes
