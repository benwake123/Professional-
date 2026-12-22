import httpx
from fastapi.testclient import TestClient

from hh import db
from hh.api.app import create_app
from hh.config import Settings, load_tuning
from hh.flags import kill_switch_on, set_kill_switch
from hh.models import AuditLog
from hh.preflight import ERROR, MISSING, OK, SKIPPED, run_preflight
from hh.util import normalize_phone


def test_blank_values_are_unset(tmp_path):
    f = tmp_path / "c.env"
    f.write_text("TWILIO_ACCOUNT_SID=\nINSTAGRAM_LOGIN_MODE=facebook\n")
    s = Settings(_env_file=str(f))
    assert s.twilio_account_sid is None
    assert s.instagram_login_mode == "facebook"


def test_preflight_reports_missing(blank_settings):
    res = {r.name: r for r in run_preflight(blank_settings)}
    assert res["Twilio SMS"].status == MISSING
    assert "TWILIO_ACCOUNT_SID" in res["Twilio SMS"].detail
    assert res["Public media storage"].status == OK  # local storage needs nothing


def test_facebook_mode_requires_page_id():
    s = Settings(_env_file=None, instagram_login_mode="facebook")
    assert "FACEBOOK_PAGE_ID" in s.missing("instagram")
    assert "FACEBOOK_PAGE_ID" not in Settings(_env_file=None).missing("instagram")


def test_live_checks_with_mock_transport():
    s = Settings(_env_file=None, twilio_account_sid="AC1", twilio_auth_token="t", twilio_from_number="+17135550100",
                 approver_1_phone="+1", approver_2_phone="+2", instagram_user_id="1", instagram_access_token="tok",
                 meta_app_id="a", meta_app_secret="b")

    def handler(req: httpx.Request) -> httpx.Response:
        if "twilio" in req.url.host:
            return httpx.Response(200, json={"status": "active"})
        return httpx.Response(200, json={"username": "hhammers", "account_type": "BUSINESS"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = {r.name: r for r in run_preflight(s, live=True, client=client)}
    assert res["Twilio SMS (live)"].status == OK
    assert res["Instagram publishing (live)"].status == OK


def test_live_flags_personal_account_and_skips_missing(blank_settings):
    s = Settings(_env_file=None, instagram_user_id="1", instagram_access_token="tok", meta_app_id="a", meta_app_secret="b")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"username": "x", "account_type": "PERSONAL"})))
    res = {r.name: r for r in run_preflight(s, live=True, client=client)}
    assert res["Instagram publishing (live)"].status == ERROR
    assert res["Twilio SMS (live)"].status == SKIPPED


def test_phone_normalization():
    assert normalize_phone("(713) 555-0100") == "+17135550100"
    assert normalize_phone("+44 20 7946 0958") == "+442079460958"
    assert normalize_phone("123") is None


def test_kill_switch_and_audit(session):
    assert kill_switch_on(session) is False
    set_kill_switch(session, True, "tester")
    session.commit()
    assert kill_switch_on(session) is True
    assert session.query(AuditLog).filter_by(action="kill_switch").count() == 1


def test_tuning_defaults(tmp_path):
    assert load_tuning(tmp_path / "missing.yaml").approval.required_approvals == 2


def test_api_admin_auth(engine, monkeypatch):
    from hh import config
    monkeypatch.setattr(config, "get_settings", lambda: Settings(_env_file=None, hh_admin_token="secret"))
    import hh.security as sec
    monkeypatch.setattr(sec, "get_settings", config.get_settings)
    import hh.api.app as appmod
    monkeypatch.setattr(appmod, "get_settings", config.get_settings)
    c = TestClient(create_app())
    assert c.get("/healthz").json()["status"] == "ok"
    assert c.get("/admin/kill-switch").status_code == 401
    h = {"x-admin-token": "secret"}
    assert c.post("/admin/kill-switch/on", headers=h).json() == {"on": True}
    assert c.get("/admin/kill-switch", headers=h).json() == {"on": True}
    assert len(c.get("/admin/preflight", headers=h).json()) >= 5
