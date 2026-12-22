from datetime import datetime, timedelta
import json

import httpx
import pytest
from sqlalchemy import select

from hh import comments, config, dashboard_data as dd, dm, jobs
from hh.config import Settings
from hh.instagram import GraphError, InstagramClient
from hh.models import Candidate, Comment, DmMessage, Draft, Escalation, Faq, Game, SourceAsset
from hh.sms_router import handle_inbound

STAFF = "+17135557777"
NOW = datetime(2026, 5, 1, 12, 0)
FRESH = datetime(2026, 4, 25)


@pytest.fixture
def st():
    return Settings(_env_file=None, approver_1_phone="+17135550001", approver_2_phone="+17135550002", escalation_phones=STAFF,
                    instagram_user_id="IGME", instagram_access_token="T", meta_app_id="a", meta_app_secret="s", hh_secret_key="k")


@pytest.fixture
def faqs(session):
    session.add_all([Game(key="g", starts_at=datetime(2026, 5, 3, 0, 30), timezone="America/Chicago", opponent="Dallas", active=True, verified_at=FRESH),
                     Faq(intent="next_game", question="q", answer="Next: {team} vs {next_game_opponent} on {next_game_date}!",
                         keywords="next game, when do you play", verified_at=FRESH, max_age_days=30, active=True)])
    session.commit()


class DmGraph:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def __call__(self, req):
        if self.fail:
            return httpx.Response(400, json={"error": {"message": "outside window", "code": 10}}, headers={"content-type": "application/json"})
        self.sent.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, json={"message_id": "m1"})


def ig(st, g):
    return InstagramClient(st, http=httpx.Client(transport=httpx.MockTransport(g)))


def ev(mid, text, sender="U1"):
    return dict(mid=mid, sender_id=sender, text=text)


def test_extract_dm_events_skips_echo_and_non_text():
    payload = {"entry": [{"messaging": [
        {"sender": {"id": "U1"}, "recipient": {"id": "IGME"}, "message": {"mid": "m1", "text": "hi"}},
        {"sender": {"id": "IGME"}, "message": {"mid": "m2", "text": "echo", "is_echo": True}},
        {"sender": {"id": "U2"}, "message": {"mid": "m3", "attachments": [{}]}}]}]}
    assert [e["mid"] for e in dm.extract_dm_events(payload)] == ["m1"]


def test_dm_sensitive_escalates_with_minimal_pii_and_dedupes(session, st, faqs):
    out = dm.process_dm(session, st, ev("m1", "We are a magazine and want an interview"), now=NOW)
    assert out and out[0].to == STAFF and "user…" in out[0].body and "media_inquiry" in out[0].body
    assert dm.process_dm(session, st, ev("m1", "dup"), now=NOW) == []                       # duplicate webhook
    assert dm.process_dm(session, st, ev("m2", "also an interview request, thanks"), now=NOW + timedelta(minutes=5)) == []   # same thread: no SMS spam
    e = session.scalar(select(Escalation))
    assert e.source == "dm" and e.last_user_message_at == NOW + timedelta(minutes=5) and "also" in e.text


def test_dm_faq_shadow_then_live(session, st, faqs, monkeypatch):
    dm.process_dm(session, st, ev("m1", "when is the next game? when do you play"), now=NOW)
    m = session.scalar(select(DmMessage))
    assert m.status == "shadow_replied" and "Dallas" in m.reply_text
    monkeypatch.setattr(config.get_tuning().comments, "mode", "live")
    g = DmGraph()
    dm.process_dm(session, st, ev("m2", "when is the next game? when do you play"), client=ig(st, g), now=NOW)
    assert g.sent[0][0].endswith("/IGME/messages") and g.sent[0][1]["recipient"] == {"id": "U1"}
    assert session.scalar(select(DmMessage).where(DmMessage.mid == "m2")).status == "auto_replied"


def test_dm_own_messages_ignored(session, st, faqs):
    assert dm.process_dm(session, st, ev("m1", "hello", sender="IGME"), now=NOW) == []
    assert session.query(DmMessage).count() == 0


def test_staff_dm_reply_respects_window_at_send_time(session, st, faqs, monkeypatch):
    dm.process_dm(session, st, ev("m1", "I want a refund please"), now=datetime.utcnow())
    session.commit()
    e = session.scalar(select(Escalation))
    g = DmGraph()
    monkeypatch.setattr(dm, "InstagramClient", lambda *a, **k: ig(st, g))
    out = handle_inbound(session, STAFF, f"REPLY {e.code} Sorry about that, please email us", st, NOW)
    assert "Posted" in out[0].body and g.sent[0][1]["message"]["text"].startswith("Sorry")
    # a different thread whose window has closed
    e2 = Escalation(source="dm", ref_id="U9", username="u", text="x", category="refund", last_user_message_at=datetime.utcnow() - timedelta(hours=30))
    session.add(e2)
    session.commit()
    out = handle_inbound(session, STAFF, f"REPLY {e2.code} hello", st, NOW)
    assert "window has closed" in out[0].body and e2.status == "open" and len(g.sent) == 1


def test_dm_text_purged_after_retention(session, st, monkeypatch):
    from hh import db as hdb
    session.add(DmMessage(mid="old", sender_id="U", text="secret", received_at=datetime.utcnow() - timedelta(days=40)))
    session.add(DmMessage(mid="new", sender_id="U", text="keep", received_at=datetime.utcnow()))
    session.commit()
    dm.purge_old_dm_text()
    session.expire_all()
    assert {m.mid: m.text for m in session.scalars(select(DmMessage))} == {"old": "", "new": "keep"}


def test_dm_disabled_by_default_in_webhook(session):
    payload = {"entry": [{"messaging": [{"sender": {"id": "U1"}, "message": {"mid": "m1", "text": "hi"}}]}]}
    dm._hook(session, payload)
    assert session.query(jobs.Job).count() == 0


def test_dm_enabled_enqueues(session, monkeypatch):
    monkeypatch.setattr(config.get_tuning().dm, "enabled", True)
    payload = {"entry": [{"messaging": [{"sender": {"id": "U1"}, "message": {"mid": "m1", "text": "hi"}}]}]}
    dm._hook(session, payload)
    dm._hook(session, payload)
    assert session.query(jobs.Job).filter_by(type="process_dm").count() == 1


def test_send_dm_error_surfaces(st):
    with pytest.raises(GraphError):
        ig(st, DmGraph(fail=True)).send_dm("U1", "hi")


# ----------------------------------------------------------------- dashboard data
def test_dashboard_overview_and_actions(session, st):
    session.add_all([SourceAsset(drive_file_id="1", revision="1", name="a.mp4", status="ready", kind="video", rights_status="unknown"),
                     Draft(status="pending", preview_token="t", expires_at=NOW, caption="hello"),
                     Candidate(asset_id=1, start=0, end=10, s_rules=85, score=85, status="auto_draft", rank=1),
                     Escalation(ref_id="c", text="x", status="open")])
    session.commit()
    ov = dd.overview(session)
    assert ov["drafts_waiting"] == 1 and ov["assets_needing_rights"] == 1 and ov["open_inquiries"] == 1 and ov["candidates_shortlisted"] == 1
    dd.set_rights(session, 1, "cleared")
    assert dd.assets(session)[0]["rights"] == "cleared"
    with pytest.raises(ValueError):
        dd.set_rights(session, 1, "maybe")
    assert dd.queue_reel(session, 1) is True and dd.queue_reel(session, 1) is False and dd.queue_reel(session, 99) is False
    dd.toggle_kill_switch(session, True)
    assert dd.overview(session)["kill_switch"] is True
    assert any(a["action"] == "rights_changed" for a in dd.audit_tail(session))
    assert dd.health(st)


def test_dashboard_login_gate(engine, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
    config.get_settings.cache_clear()
    monkeypatch.setenv("HH_ADMIN_TOKEN", "letmein")
    try:
        at = AppTest.from_file(app, default_timeout=30).run()
        assert not at.exception and len(at.text_input) == 1            # locked: only the password box
        assert not any(m.label for m in at.metric)
        at.text_input[0].set_value("wrong").run()
        assert any("Wrong token" in e.value for e in at.error)
        at.text_input[0].set_value("letmein").run()
        assert not at.exception and at.title[0].value == "Overview"
        assert len(at.metric) >= 8
    finally:
        config.get_settings.cache_clear()


def test_dashboard_locked_without_token(engine, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
    config.get_settings.cache_clear()
    monkeypatch.delenv("HH_ADMIN_TOKEN", raising=False)
    monkeypatch.setattr(config, "CREDENTIALS_FILE", Path("/nonexistent"))
    monkeypatch.setitem(config.Settings.model_config, "env_file", "/nonexistent")
    try:
        at = AppTest.from_file(app, default_timeout=30).run()
        assert any("locked" in e.value for e in at.error)
    finally:
        config.get_settings.cache_clear()


def test_subscribe_webhooks_and_dm_byte_limit(session, st, monkeypatch):
    seen = []
    c = InstagramClient(st, http=httpx.Client(transport=httpx.MockTransport(lambda r: (seen.append((r.url.path, r.content.decode())), httpx.Response(200, json={"success": True}))[1])))
    assert c.subscribe_webhooks(["comments", "messages"])
    assert seen[0][0].endswith("/IGME/subscribed_apps") and "comments%2Cmessages" in seen[0][1]
    e = Escalation(source="dm", ref_id="U", username="u", text="x", category="refund", last_user_message_at=datetime.utcnow())
    session.add(e)
    session.commit()
    out = handle_inbound(session, STAFF, f"REPLY {e.code} " + "é" * 600, st, NOW)      # 600 chars = 1200 bytes
    assert "too long" in out[0].body and "bytes" in out[0].body
