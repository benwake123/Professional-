from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import select

from hh import db, jobs
from hh.drive import DriveFile
from hh.ingest import classify_path, parse_filename, run_ingest, sniff
from hh.knowledge import faq_is_fresh, next_game, sync_knowledge
from hh.models import BrandAsset, Faq, Game, Job, Player, SourceAsset
from hh.storage import LocalStorage

MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


class FakeDrive:
    def __init__(self, files):
        self.files = files  # (DriveFile, bytes)
        self.downloads = 0

    def walk(self):
        return iter([f for f, _ in self.files])

    def download(self, file_id, dest: Path):
        self.downloads += 1
        dest.write_bytes(dict((f.id, b) for f, b in self.files)[file_id])
        return dest


def df(id_, name, path, rev="r1", size=100):
    return DriveFile(id_, name, "video/mp4", size, rev, path)


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path / "store")


def test_filename_and_path_parsing():
    assert parse_filename("2026-03-14_vs_Dallas-Mavs_clip.mp4") == {
        "event_date": datetime(2026, 3, 14), "opponent": "Dallas Mavs"}
    assert parse_filename("clip.mp4") == {}
    assert classify_path(("Incoming Content", "match footage")) == "Match Footage"
    assert classify_path(("Incoming Content",)) == "Uncategorized"


def test_sniff(tmp_path):
    p = tmp_path / "a.mp4"
    p.write_bytes(MP4)
    assert sniff(p, ".mp4")
    p.write_bytes(b"not video at all")
    assert not sniff(p, ".mp4")
    p.write_bytes(b"")
    assert not sniff(p, ".mp4")


def test_ingest_store_dedupe_invalid_and_brand(session, storage):
    inc = ("Incoming Content", "Match Footage")
    drive = FakeDrive([
        (df("1", "2026-03-14_vs_Dallas.mp4", inc), MP4),
        (df("2", "copy_of_same.mp4", inc), MP4),            # duplicate content
        (df("3", "broken.mp4", inc), b"garbage garbage"),   # corrupt
        (df("4", "notes.docx", inc), b"x"),                 # unsupported
        (df("5", "logo.png", ("Brand Assets", "Logos")), b"\x89PNG\r\n\x1a\n" + b"0" * 10),
        (df("6", "ignored.mp4", ("Pending Approval",)), MP4),
    ])
    rep = run_ingest(session, drive, storage)
    assert (rep.stored, rep.duplicates, rep.invalid, rep.brand_assets) == (1, 1, 2, 1)
    a = session.scalar(select(SourceAsset).where(SourceAsset.drive_file_id == "1"))
    assert a.status == "stored" and a.category == "Match Footage" and a.opponent == "Dallas"
    assert a.rights_status == "unknown"
    assert storage.exists(a.storage_key)
    assert session.scalar(select(BrandAsset)).kind == "Logos"
    assert session.query(Job).filter_by(type="process_asset").count() == 1

    # second run: nothing re-downloaded or duplicated
    before = drive.downloads
    rep2 = run_ingest(session, drive, storage)
    assert rep2.stored == 0 and rep2.skipped_known == 4 and drive.downloads == before


def test_changed_revision_is_new_asset(session, storage):
    inc = ("Incoming Content", "Photos")
    f1 = DriveFile("9", "a.jpg", "image/jpeg", 40, "rev1", inc)
    run_ingest(session, FakeDrive([(f1, JPG)]), storage)
    f2 = DriveFile("9", "a.jpg", "image/jpeg", 41, "rev2", inc)
    run_ingest(session, FakeDrive([(f2, JPG + b"1")]), storage)
    assert session.query(SourceAsset).filter_by(drive_file_id="9", status="stored").count() == 2


def test_worker_marks_asset_ready(session, storage, engine):
    import hh.ingest  # noqa: F401
    run_ingest(session, FakeDrive([(df("1", "a.mp4", ("Incoming Content", "Practice")), MP4)]), storage)
    assert jobs.run_one()          # process_asset (it then queues video analysis)
    session.expire_all()
    assert session.scalar(select(SourceAsset)).status == "ready"


def test_job_retry_and_failure(session):
    calls = []

    @jobs.register("boom")
    def boom(payload):
        calls.append(1)
        raise RuntimeError("nope")

    jobs.enqueue(session, "boom", {}, max_attempts=2)
    session.commit()
    assert jobs.run_one() and len(calls) == 1
    session.expire_all()
    job = session.scalar(select(Job))
    assert job.status == "queued" and job.run_at > datetime.utcnow()
    job.run_at = datetime(2000, 1, 1)
    session.commit()
    assert jobs.run_one()
    session.expire_all()
    assert session.scalar(select(Job)).status == "failed"


def test_job_dedupe(session):
    assert jobs.enqueue(session, "x", dedupe_key="k") is not None
    assert jobs.enqueue(session, "x", dedupe_key="k") is None


class FakeSheets:
    def __init__(self, tabs):
        self.tabs = tabs

    def read_tab(self, name):
        return self.tabs.get(name, [])


def test_sync_knowledge(session):
    tabs = {
        "Games": [
            {"date": "2026-05-01", "time": "7:30 PM", "opponent": "Dallas", "venue": "Toyota Center", "ticket url": "https://t.example/1"},
            {"date": "garbage", "opponent": "Bad"},
        ],
        "Players": [{"name": "Sam Lee", "number": "7", "instagram": "@samlee"}, {"name": ""}],
        "Sponsors": [{"name": "Acme", "obligations": "logo in every sponsored post"}],
        "FAQs": [{"intent": "Next Game", "answer": "See schedule", "keywords": "next game, when", "verified": "2026-04-20"}],
    }
    rep = sync_knowledge(session, FakeSheets(tabs))
    assert rep.counts == {"games": 1, "players": 1, "sponsors": 1, "faqs": 1}
    assert len(rep.errors) == 2
    g = session.scalar(select(Game))
    assert g.starts_at == datetime(2026, 5, 2, 0, 30)  # 7:30 PM CDT -> UTC
    assert session.scalar(select(Player)).instagram_handle == "samlee"
    assert next_game(session, datetime(2026, 4, 1)).opponent == "Dallas"

    # remove the game from the sheet -> deactivated, not deleted
    tabs["Games"] = []
    sync_knowledge(session, FakeSheets(tabs))
    assert session.scalar(select(Game)).active is False
    assert next_game(session, datetime(2026, 4, 1)) is None


def test_faq_freshness(session):
    f = Faq(intent="a", question="q", answer="a", verified_at=datetime(2026, 4, 20), max_age_days=30, active=True)
    assert faq_is_fresh(f, datetime(2026, 5, 1))
    assert not faq_is_fresh(f, datetime(2026, 6, 1))
    assert not faq_is_fresh(Faq(intent="b", question="q", answer="a", active=True), datetime(2026, 5, 1))
