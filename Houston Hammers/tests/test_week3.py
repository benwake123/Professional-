from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from hh import approvals, config, db, jobs, scheduler, sms
from hh.api.app import create_app
from hh.config import Settings
from hh.models import Approval, AuditLog, Draft, SmsMessage
from hh.sms import twilio_signature
from hh.sms_router import handle_inbound, parse
from hh.storage import LocalStorage

A, B, OUTSIDER = "+17135550001", "+17135550002", "+17135559999"
NOW = datetime(2026, 6, 1, 12, 0)


@pytest.fixture
def st():
    return Settings(_env_file=None, approver_1_name="Ann", approver_1_phone=A, approver_2_name="Bo", approver_2_phone=B,
                    twilio_account_sid="AC1", twilio_auth_token="tok", twilio_from_number="+17135550100",
                    hh_public_base_url="https://hh.example.com")


@pytest.fixture
def draft(session):
    d = approvals.create_draft(session, caption="Big rally!", media_key="k.mp4", now=NOW)
    session.commit()
    return d


def say(session, st, phone, text, now=NOW):
    out = handle_inbound(session, phone, text, st, now)
    session.commit()
    return out


def test_parse():
    assert parse("approve 1042") == ("APPROVE", 1042, "")
    assert parse("REJECT #1042 too dark") == ("REJECT", 1042, "too dark")
    assert parse("EDIT 1042 New caption here") == ("EDIT", 1042, "New caption here")
    assert parse("status") == ("STATUS", None, "")


def test_two_approvals_publish_ready(session, st, draft):
    out = say(session, st, A, f"APPROVE {draft.code}")
    assert draft.status == "pending" and "Waiting for Bo" in out[0].body
    out = say(session, st, B, f"approve {draft.code}")
    assert draft.status == "approved"
    assert {o.to for o in out} == {A, B} and "APPROVED" in out[0].body


def test_same_person_twice_does_not_approve(session, st, draft):
    say(session, st, A, f"APPROVE {draft.code}")
    say(session, st, A, f"APPROVE {draft.code}")
    assert draft.status == "pending"


def test_reject_is_final_and_purges(session, st, draft, tmp_path, monkeypatch):
    say(session, st, A, f"APPROVE {draft.code}")
    out = say(session, st, B, f"REJECT {draft.code} off brand")
    assert draft.status == "rejected" and "off brand" in draft.decision_reason
    assert {o.to for o in out} == {A, B}
    assert say(session, st, A, f"APPROVE {draft.code}")[0].body.endswith("already rejected.")
    store = LocalStorage(tmp_path / "s")
    (tmp_path / "k.mp4").write_bytes(b"x")
    store.put_file("k.mp4", tmp_path / "k.mp4")
    monkeypatch.setattr("hh.storage.get_storage", lambda *a: store)
    assert jobs.run_until_empty() == 1
    session.expire_all()
    d = session.get(Draft, draft.id)
    assert d.media_key is None and d.caption == "" and not store.exists("k.mp4")


def test_unknown_sender_is_silent_and_audited(session, st, draft):
    assert say(session, st, OUTSIDER, f"APPROVE {draft.code}") == []
    assert draft.status == "pending"
    assert session.query(AuditLog).filter_by(action="sms_rejected_sender").count() == 1


def test_staff_who_is_not_approver_cannot_approve(session):
    st = Settings(_env_file=None, approver_1_phone=A, approver_2_phone=B, escalation_phones="+17135557777")
    d = approvals.create_draft(session, caption="c", media_key=None, now=NOW)
    out = handle_inbound(session, "+17135557777", f"APPROVE {d.code}", st, NOW)
    assert "Not authorised" in out[0].body and d.status == "pending"


def test_expiry(session, st, draft):
    late = NOW + timedelta(hours=25)
    out = say(session, st, A, f"APPROVE {draft.code}", now=late)
    assert draft.status == "expired" and "expired" in out[0].body
    # background expiry notifies both
    d2 = approvals.create_draft(session, caption="x", media_key=None, now=NOW)
    session.commit()
    res = approvals.expire_due(session, st, late)
    assert d2.status == "expired" and {o.to for o in res.outbound} == {A, B}


def test_edit_invalidates_approvals(session, st, draft):
    say(session, st, A, f"APPROVE {draft.code}")
    out = say(session, st, B, f"EDIT {draft.code} Better caption")
    assert draft.revision == 2 and draft.caption == "Better caption" and draft.status == "pending"
    assert {o.to for o in out} == {A, B} and "v2" in out[0].body
    say(session, st, B, f"APPROVE {draft.code}")
    assert draft.status == "pending"            # A's v1 approval no longer counts
    say(session, st, A, f"APPROVE {draft.code}")
    assert draft.status == "approved"
    assert session.query(Approval).filter_by(draft_id=draft.id).count() == 3


def test_hold_and_release(session, st, draft):
    say(session, st, A, f"HOLD {draft.code}")
    assert draft.status == "held"
    say(session, st, A, f"APPROVE {draft.code}")
    assert draft.status == "pending"
    say(session, st, B, f"APPROVE {draft.code}")
    assert draft.status == "approved"


def test_status_and_help(session, st, draft):
    assert "#%d" % draft.code in say(session, st, A, "STATUS")[0].body
    assert "Commands" in say(session, st, A, "???")[0].body
    assert "No draft" in say(session, st, A, "APPROVE 9999")[0].body


def test_submit_message(session, st, draft):
    res = approvals.submit_for_approval(session, draft, st)
    assert {o.to for o in res.outbound} == {A, B}
    body = res.outbound[0].body
    assert f"APPROVE {draft.code}" in body and f"https://hh.example.com/preview/{draft.code}/{draft.preview_token}" in body


# ---------------------------------------------------------------- web layer
class FakeSender:
    def __init__(self):
        self.sent = []

    def send(self, to, body):
        self.sent.append((to, body))
        return f"SM{len(self.sent)}"


@pytest.fixture
def client(engine, st, monkeypatch, tmp_path):
    for mod in (config, sms):
        monkeypatch.setattr(mod, "get_settings", lambda: st)
    import hh.scheduler as sch
    monkeypatch.setattr(sch, "get_settings", lambda: st)
    fake = FakeSender()
    sms.set_sender(fake)
    store = LocalStorage(tmp_path / "s")
    monkeypatch.setattr("hh.api.sms_webhook.get_storage", lambda: store)
    yield TestClient(create_app()), fake, store
    sms.set_sender(None)


def post(c, st, **form):
    url = "https://hh.example.com/webhooks/twilio/sms"
    sig = twilio_signature(url, form, st.twilio_auth_token)
    return c.post("/webhooks/twilio/sms", data=form, headers={"X-Twilio-Signature": sig})


def test_webhook_signature_required(client, st):
    c, fake, _ = client
    assert c.post("/webhooks/twilio/sms", data={"From": A, "Body": "STATUS", "MessageSid": "SM1"}).status_code == 403
    assert fake.sent == []


def test_webhook_end_to_end_and_duplicate_delivery(client, st):
    c, fake, _ = client
    with db.session_scope() as s:
        d = approvals.create_draft(s, caption="hi", media_key=None, now=datetime.utcnow())
        code = d.code
    r = post(c, st, From=A, Body=f"APPROVE {code}", MessageSid="SM100")
    assert r.status_code == 200 and "<Response/>" in r.text
    assert len(fake.sent) == 1
    post(c, st, From=A, Body=f"APPROVE {code}", MessageSid="SM100")   # Twilio retry
    assert len(fake.sent) == 1
    post(c, st, From=B, Body=f"APPROVE {code}", MessageSid="SM101")
    with db.session_scope() as s:
        assert s.scalar(select(Draft)).status == "approved"
        assert s.query(SmsMessage).filter_by(direction="in").count() == 2
    assert {t for t, _ in fake.sent} >= {A, B}


def test_preview_links(client, st, tmp_path):
    c, _, store = client
    (tmp_path / "v.mp4").write_bytes(b"vid")
    store.put_file("v.mp4", tmp_path / "v.mp4")
    with db.session_scope() as s:
        d = approvals.create_draft(s, caption="Hello <b>x</b>", media_key="v.mp4", now=datetime.utcnow())
        code, tok = d.code, d.preview_token
    r = c.get(f"/preview/{code}/{tok}")
    assert r.status_code == 200 and "&lt;b&gt;" in r.text
    assert c.get(f"/preview/{code}/{tok}/media").content == b"vid"
    assert c.get(f"/preview/{code}/wrongtoken").status_code == 404
    with db.session_scope() as s:
        s.get(Draft, code - 1000).status = "rejected"
    assert c.get(f"/preview/{code}/{tok}").status_code == 404


def test_scheduler_expires_and_texts(client, st):
    c, fake, _ = client
    with db.session_scope() as s:
        approvals.create_draft(s, caption="old", media_key=None, now=datetime.utcnow() - timedelta(hours=30))
    scheduler.tick()
    assert len(fake.sent) == 2 and "EXPIRED" in fake.sent[0][1]
