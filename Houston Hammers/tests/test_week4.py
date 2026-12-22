from datetime import datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from hh import approvals, publisher
from hh.config import Settings
from hh.flags import set_kill_switch
from hh.instagram import GraphError, InstagramClient
from hh.models import Approval, AuditLog, Draft, SourceAsset
from hh.publisher import gate, process_publishing, refresh_token_if_due
from hh.secretstore import get_secret
from hh.sms_router import handle_inbound
from hh.storage import LocalStorage, sign_media

A, B = "+17135550001", "+17135550002"
NOW = datetime(2026, 6, 1, 12, 0)


@pytest.fixture
def st():
    return Settings(_env_file=None, approver_1_name="Ann", approver_1_phone=A, approver_2_name="Bo", approver_2_phone=B,
                    instagram_user_id="17841", instagram_access_token="TOK", meta_app_id="a", meta_app_secret="b",
                    hh_public_base_url="https://hh.example.com", hh_secret_key="s3cret", escalation_phones="+17135557777")


@pytest.fixture
def storage(tmp_path):
    store = LocalStorage(tmp_path / "s", "https://hh.example.com", "s3cret")
    for n in ("r.mp4", "p.jpg", "q.jpg", "x.png"):
        (tmp_path / n).write_bytes(b"data")
        store.put_file(n, tmp_path / n)
    return store


class FakeGraph:
    """Minimal fake of the Instagram Graph API publishing endpoints."""

    def __init__(self):
        self.calls = []
        self.status_code = "FINISHED"
        self.fail_publish_once = False
        self.published = False
        self.error = None
        self.n = 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        body = dict(httpx.QueryParams(req.content.decode())) if req.method == "POST" else dict(req.url.params)
        self.calls.append((req.method, path, body))
        if self.error and path.endswith("/media"):
            return self.error
        if path.endswith("/media") and req.method == "POST":
            self.n += 1
            return httpx.Response(200, json={"id": f"C{self.n}"})
        if path.endswith("/media_publish"):
            if self.fail_publish_once:
                self.fail_publish_once = False
                self.published = True            # published remotely but we lost the response
                return httpx.Response(500, json={"error": {"message": "boom", "code": 2}})
            self.published = True
            return httpx.Response(200, json={"id": "M1"})
        if path.endswith("/media") and req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "M1", "caption": "Great rally", "permalink": "https://ig/p/1"}]})
        if path.startswith("/v21.0/C"):
            code = "PUBLISHED" if self.published else self.status_code
            return httpx.Response(200, json={"status_code": code})
        if path.endswith("/M1"):
            return httpx.Response(200, json={"permalink": "https://ig/p/1"})
        return httpx.Response(404, json={"error": {"message": "unexpected", "code": 100}})


def client_for(st, graph):
    return InstagramClient(st, http=httpx.Client(transport=httpx.MockTransport(graph)))


def approved_draft(session, st, media_type="reel", media_key="r.mp4", caption="Great rally", **kw):
    d = approvals.create_draft(session, caption=caption, media_key=media_key, media_type=media_type, now=NOW, **kw)
    session.commit()
    handle_inbound(session, A, f"APPROVE {d.code}", st, NOW)
    handle_inbound(session, B, f"APPROVE {d.code}", st, NOW)
    session.commit()
    assert d.status == "approved"
    return d


def run(session, st, graph, storage, now=NOW):
    return process_publishing(session, st, client_for(st, graph), storage, now)


def test_happy_path_reel(session, st, storage):
    d = approved_draft(session, st)
    g = FakeGraph()
    run(session, st, g, storage)                 # creates container
    assert d.status == "publishing" and d.container_id == "C1"
    create = [c for c in g.calls if c[1].endswith("/media") and c[0] == "POST"][0][2]
    assert create["media_type"] == "REELS" and "sig=" in create["video_url"] and create["caption"] == "Great rally"
    out = run(session, st, g, storage)           # finished -> publish
    assert d.status == "published" and d.instagram_media_id == "M1" and d.permalink == "https://ig/p/1"
    assert {o.to for o in out} == {A, B} and "LIVE" in out[0].body
    run(session, st, g, storage)                 # nothing happens twice
    assert sum(1 for c in g.calls if c[1].endswith("media_publish")) == 1


def test_in_progress_then_finished_and_timeout(session, st, storage):
    d = approved_draft(session, st)
    g = FakeGraph()
    g.status_code = "IN_PROGRESS"
    run(session, st, g, storage)
    run(session, st, g, storage, NOW + timedelta(seconds=5))
    assert d.status == "publishing"
    g.status_code = "FINISHED"
    run(session, st, g, storage, NOW + timedelta(minutes=2))
    assert d.status == "published"

    d2 = approved_draft(session, st, caption="second")
    g2 = FakeGraph()
    g2.status_code = "IN_PROGRESS"
    run(session, st, g2, storage)
    out = run(session, st, g2, storage, NOW + timedelta(minutes=45))
    assert d2.status == "publish_failed" and "in time" in d2.publish_error
    assert any(o.to == "+17135557777" for o in out)   # staff alerted


def test_lost_publish_response_does_not_duplicate(session, st, storage):
    d = approved_draft(session, st)
    g = FakeGraph()
    g.fail_publish_once = True
    run(session, st, g, storage)
    run(session, st, g, storage)                      # publish call errors (transient) but IG published it
    assert d.status == "publishing" and d.next_attempt_at is not None
    run(session, st, g, storage, NOW + timedelta(hours=1))
    assert d.status == "published" and d.instagram_media_id == "M1"
    assert sum(1 for c in g.calls if c[1].endswith("media_publish")) == 1


def test_gate_blocks_unapproved_unrights_and_kill_switch(session, st, storage):
    # rights not cleared
    asset = SourceAsset(drive_file_id="1", revision="1", name="a.mp4", status="stored", rights_status="unknown")
    session.add(asset)
    session.commit()
    d = approved_draft(session, st, asset_id=asset.id)
    g = FakeGraph()
    out = run(session, st, g, storage)
    assert d.status == "publish_failed" and "rights" in d.publish_error and g.calls == []
    assert {o.to for o in out} >= {A, B}

    # kill switch halts everything
    d2 = approved_draft(session, st, caption="another")
    set_kill_switch(session, True, "t")
    session.commit()
    run(session, st, g, storage)
    assert d2.status == "approved" and g.calls == []
    set_kill_switch(session, False, "t")
    session.commit()
    run(session, st, g, storage)
    assert d2.status == "publishing"


def test_gate_requires_valid_approvals_even_if_status_forced(session, st, storage):
    d = approvals.create_draft(session, caption="x", media_key="r.mp4", now=NOW)
    d.status = "approved"          # someone tampered with the row
    session.commit()
    problems = gate(session, d, st, storage, NOW)
    assert any("approvals" in p for p in problems)


def test_gate_media_caption_sponsor_rules(session, st, storage):
    d = approved_draft(session, st, media_type="image", media_key="x.png")
    assert any("must be" in p for p in gate(session, d, st, storage, NOW))
    d = approved_draft(session, st, media_type="reel", media_key="nope.mp4", caption="y")
    assert any("missing" in p for p in gate(session, d, st, storage, NOW))
    d = approved_draft(session, st, caption="#a " * 31)
    assert any("hashtags" in p for p in gate(session, d, st, storage, NOW))
    d = approved_draft(session, st, caption="Thanks Acme!", template="sponsor_spotlight")
    assert any("disclosure" in p for p in gate(session, d, st, storage, NOW))
    d.caption = "Thanks Acme! #ad"
    assert gate(session, d, st, storage, NOW) == []


def test_carousel(session, st, storage):
    d = approved_draft(session, st, media_type="carousel", media_key=None)
    d.media_keys = ["p.jpg", "q.jpg"]
    session.commit()
    g = FakeGraph()
    run(session, st, g, storage)
    posts = [c[2] for c in g.calls if c[1].endswith("/media") and c[0] == "POST"]
    assert posts[0]["is_carousel_item"] == "true" and posts[2]["media_type"] == "CAROUSEL" and posts[2]["children"] == "C1,C2"


def test_transient_error_retries_then_fails_and_token_error(session, st, storage):
    d = approved_draft(session, st)
    g = FakeGraph()
    g.error = httpx.Response(500, json={"error": {"message": "down", "code": 2}})
    for i in range(10):
        run(session, st, g, storage, NOW + timedelta(hours=i * 2))
    assert d.status == "publish_failed" and d.publish_attempts >= 5

    d2 = approved_draft(session, st, caption="tok")
    g2 = FakeGraph()
    g2.error = httpx.Response(400, json={"error": {"message": "expired", "code": 190}})
    run(session, st, g2, storage)
    assert d2.status == "publish_failed" and "token" in d2.publish_error.lower()


def test_retry_command(session, st, storage):
    d = approved_draft(session, st)
    d.status, d.publish_error = "publish_failed", "x"
    session.commit()
    out = handle_inbound(session, A, f"RETRY {d.code}", st, NOW)
    assert d.status == "approved" and "queued" in out[0].body


def test_token_refresh_stores_encrypted(session, st):
    def handler(req):
        assert "refresh_access_token" in req.url.path
        return httpx.Response(200, json={"access_token": "NEWTOK", "expires_in": 5183944})

    c = InstagramClient(st, http=httpx.Client(transport=httpx.MockTransport(handler)))
    refresh_token_if_due(session, st, c, NOW)
    session.commit()
    assert get_secret(session, st, "instagram_access_token") == "NEWTOK"
    from hh.models import SystemFlag
    assert "NEWTOK" not in session.get(SystemFlag, "secret:instagram_access_token").value
    assert refresh_token_if_due(session, st, c, NOW + timedelta(days=1)) == []   # throttled


def test_signed_media_url(storage):
    url = storage.publish_url("r.mp4", 60)
    assert url.startswith("https://hh.example.com/media/r.mp4?exp=") and "&sig=" in url
    assert sign_media("s3cret", "r.mp4", 1) != sign_media("other", "r.mp4", 1)


def test_graph_error_classification():
    assert GraphError(500, None, None, "x").transient
    assert GraphError(400, 4, None, "rate").transient
    assert not GraphError(400, 100, None, "bad").transient
    assert GraphError(400, 190, None, "tok").token_problem


def test_additive_migration(tmp_path):
    from sqlalchemy import create_engine, text

    from hh import db
    e = create_engine(f"sqlite:///{tmp_path}/old.db")
    with e.begin() as c:   # a "week 3" drafts table lacking the week 4 columns
        c.execute(text("CREATE TABLE drafts (id INTEGER PRIMARY KEY, status VARCHAR(20))"))
        c.execute(text("INSERT INTO drafts (id,status) VALUES (1,'pending')"))
    db.configure(engine=e)
    db.init_db()
    with e.connect() as c:
        cols = {r[1] for r in c.execute(text("PRAGMA table_info(drafts)"))}
        assert {"container_id", "publish_attempts", "permalink"} <= cols
        assert c.execute(text("SELECT publish_attempts FROM drafts")).scalar() == 0
