"""Drive -> storage ingestion: download new files, validate, deduplicate,
categorize, record, and enqueue processing. Originals in Drive are never touched."""
from __future__ import annotations

import hashlib
import logging
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from hh import jobs
from hh.audit import audit
from hh.config import get_tuning
from hh.drive import DriveClient, DriveFile
from hh.models import BrandAsset, SourceAsset
from hh.storage import Storage

log = logging.getLogger(__name__)

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
BRAND_EXT = VIDEO_EXT | IMAGE_EXT | {".ttf", ".otf", ".woff", ".woff2", ".mp3", ".wav", ".m4a", ".json", ".psd", ".svg", ".pdf"}
CATEGORIES = {"match footage": "Match Footage", "practice": "Practice", "photos": "Photos",
              "sponsorships": "Sponsorships", "announcements": "Announcements"}


def sniff(path: Path, ext: str) -> bool:
    """Cheap magic-byte check that the file really is what its extension claims."""
    head = path.read_bytes()[:16] if path.stat().st_size else b""
    if not head:
        return False
    if ext in (".mp4", ".mov", ".m4v", ".heic"):
        return head[4:8] == b"ftyp"
    if ext in (".jpg", ".jpeg"):
        return head[:3] == b"\xff\xd8\xff"
    if ext == ".png":
        return head[:8] == b"\x89PNG\r\n\x1a\n"
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext in (".mkv", ".webm"):
        return head[:4] == b"\x1a\x45\xdf\xa3"
    return True


def parse_filename(name: str) -> dict:
    """Optional convention: 2026-03-14_vs_Dallas_Smith-Jones.mp4 (date, opponent, players)."""
    stem = Path(name).stem
    out: dict = {}
    m = re.match(r"(\d{4}-\d{2}-\d{2})", stem)
    if m:
        try:
            out["event_date"] = datetime.strptime(m.group(1), "%Y-%m-%d")
        except ValueError:
            pass
    m = re.search(r"(?:^|_)vs_([A-Za-z0-9\-]+)", stem)
    if m:
        out["opponent"] = m.group(1).replace("-", " ")
    return out


def classify_path(path: tuple[str, ...]) -> str:
    if len(path) >= 2:
        return CATEGORIES.get(path[1].strip().lower(), path[1])
    return "Uncategorized"


@dataclass
class IngestReport:
    stored: int = 0
    duplicates: int = 0
    invalid: int = 0
    skipped_known: int = 0
    brand_assets: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (f"stored={self.stored} duplicates={self.duplicates} invalid={self.invalid} "
                f"known={self.skipped_known} brand={self.brand_assets} errors={len(self.errors)}")


def _kind(ext: str) -> str:
    return "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "other"


def _download_hash(drive: DriveClient, f: DriveFile, tmp: Path) -> tuple[Path, str]:
    drive.download(f.id, tmp)
    h = hashlib.sha256()
    with open(tmp, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return tmp, h.hexdigest()


def _ingest_incoming(s: Session, drive: DriveClient, storage: Storage, f: DriveFile, rep: IngestReport) -> None:
    if s.scalar(select(SourceAsset.id).where(SourceAsset.drive_file_id == f.id, SourceAsset.revision == f.revision)):
        rep.skipped_known += 1
        return
    ext = Path(f.name).suffix.lower()
    asset = SourceAsset(drive_file_id=f.id, revision=f.revision, name=f.name, drive_path="/".join(f.path),
                        category=classify_path(f.path), kind=_kind(ext), mime_type=f.mime_type,
                        size_bytes=f.size, **parse_filename(f.name))
    s.add(asset)
    max_bytes = get_tuning().ingest.max_file_mb * 1024 * 1024
    if ext not in VIDEO_EXT | IMAGE_EXT:
        asset.status, asset.status_reason = "invalid", f"unsupported format {ext or '(none)'}"
        rep.invalid += 1
    elif f.size > max_bytes:
        asset.status, asset.status_reason = "invalid", f"larger than {get_tuning().ingest.max_file_mb} MB"
        rep.invalid += 1
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp, digest = _download_hash(drive, f, Path(td) / f"dl{ext}")
            asset.sha256, asset.size_bytes = digest, tmp.stat().st_size
            if not sniff(tmp, ext):
                asset.status, asset.status_reason = "invalid", "file content does not match extension (corrupt?)"
                rep.invalid += 1
            else:
                dup = s.scalar(select(SourceAsset).where(SourceAsset.sha256 == digest, SourceAsset.status.in_(("stored", "ready"))))
                if dup:
                    asset.status, asset.status_reason = "duplicate", f"same content as asset {dup.id}"
                    asset.storage_key = dup.storage_key
                    rep.duplicates += 1
                else:
                    key = f"originals/{digest[:2]}/{digest}{ext}"
                    storage.put_file(key, tmp, f.mime_type)
                    asset.storage_key, asset.status = key, "stored"
                    rep.stored += 1
    s.flush()
    if asset.status == "stored":
        jobs.enqueue(s, "process_asset", {"asset_id": asset.id}, dedupe_key=f"process_asset:{asset.id}")
    audit(s, "ingest", f"asset_{asset.status}", subject=str(asset.id), detail={"file": f.name, "reason": asset.status_reason})


def _ingest_brand(s: Session, drive: DriveClient, storage: Storage, f: DriveFile, rep: IngestReport) -> None:
    ext = Path(f.name).suffix.lower()
    if ext not in BRAND_EXT or len(f.path) < 2:
        return
    row = s.scalar(select(BrandAsset).where(BrandAsset.drive_file_id == f.id))
    if row and row.revision == f.revision:
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = drive.download(f.id, Path(td) / f"dl{ext}")
        key = f"brand/{f.path[1]}/{f.id}{ext}"
        storage.put_file(key, tmp, f.mime_type)
    if row:
        row.revision, row.name, row.kind, row.storage_key = f.revision, f.name, f.path[1], key
    else:
        s.add(BrandAsset(drive_file_id=f.id, revision=f.revision, kind=f.path[1], name=f.name, storage_key=key))
    rep.brand_assets += 1


def run_ingest(s: Session, drive: DriveClient, storage: Storage) -> IngestReport:
    t = get_tuning().ingest
    rep = IngestReport()
    for f in drive.walk():
        top = f.path[0].strip().lower() if f.path else ""
        try:
            if top == t.incoming_folder.lower():
                _ingest_incoming(s, drive, storage, f, rep)
            elif top == t.brand_folder.lower():
                _ingest_brand(s, drive, storage, f, rep)
            s.commit()
        except Exception as e:  # noqa: BLE001  one bad file must not stop the run
            s.rollback()
            log.exception("ingest failed for %s", f.name)
            rep.errors.append(f"{f.name}: {e}")
    return rep


@jobs.register("process_asset")
def _process_asset(payload: dict) -> None:
    """Placeholder analysis step: later weeks add highlight detection here."""
    from hh import db

    with db.session_scope() as s:
        a = s.get(SourceAsset, payload["asset_id"])
        if a and a.status == "stored":
            a.status = "ready"
            if a.kind == "video" and a.category in get_tuning().highlights.analyze_categories:
                jobs.enqueue(s, "analyze_asset", {"asset_id": a.id}, dedupe_key=f"analyze:{a.id}")
