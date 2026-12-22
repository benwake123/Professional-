"""Human review sheets: the way to create *real* training labels.

`export_review` cuts short preview clips (a spread of top, middle and bottom ranked
candidates so the model also sees what is NOT a highlight) and a labels.csv.
Reviewers fill the `label` column (1/good/yes or 0/bad/no); `import_labels` stores it."""
from __future__ import annotations

import csv
import random
import subprocess
import tempfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from hh.audit import audit
from hh.models import Candidate, SourceAsset
from hh.render.video import ffmpeg_exe
from hh.storage import Storage

GOOD, BAD = {"1", "good", "yes", "y", "true"}, {"0", "bad", "no", "n", "false"}


def pick_for_review(rows: list[Candidate], n: int, seed: int = 0) -> list[Candidate]:
    """Stratified: a third from the top, a third from the bottom, a third random from the rest."""
    rows = sorted(rows, key=lambda r: -r.score)
    if len(rows) <= n:
        return rows
    k = max(1, n // 3)
    top, bottom = rows[:k], rows[-k:]
    rest = rows[k:-k]
    random.Random(seed).shuffle(rest)
    return sorted({r.id: r for r in top + bottom + rest[: n - 2 * k]}.values(), key=lambda r: -r.score)


def export_review(s: Session, storage: Storage, asset_id: int, out_dir: Path, n: int = 30) -> Path:
    a = s.get(SourceAsset, asset_id)
    if a is None or not a.storage_key:
        raise ValueError("asset not found or not stored")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = pick_for_review(list(s.scalars(select(Candidate).where(Candidate.asset_id == asset_id))), n)
    exe = ffmpeg_exe()
    csv_path = out_dir / "labels.csv"
    with tempfile.TemporaryDirectory() as td, open(csv_path, "w", newline="") as fh:
        src = storage.fetch(a.storage_key, Path(td) / f"src{Path(a.storage_key).suffix}")
        w = csv.writer(fh)
        w.writerow(["candidate_id", "file", "start", "end", "label", "notes"])   # score is hidden on purpose (avoid anchoring)
        for c in cands:
            name = f"cand_{c.id}.mp4"
            subprocess.run([exe, "-v", "error", "-y", "-ss", f"{c.start:.2f}", "-i", str(src), "-t", f"{c.end - c.start:.2f}",
                            "-vf", "scale=480:-2", "-c:v", "libx264", "-crf", "28", "-c:a", "aac", "-b:a", "64k", str(out_dir / name)], check=True)
            w.writerow([c.id, name, f"{c.start:.1f}", f"{c.end:.1f}", "", ""])
    return csv_path


def import_labels(s: Session, csv_path: Path, source: str = "review_sheet") -> dict:
    done = skipped = 0
    for row in csv.DictReader(open(csv_path, newline="")):
        raw = (row.get("label") or "").strip().lower()
        if raw == "":
            skipped += 1               # unreviewed clips are NEVER treated as rejected
            continue
        if raw not in GOOD | BAD:
            raise ValueError(f"candidate {row.get('candidate_id')}: label must be 1/0/good/bad, got {raw!r}")
        c = s.get(Candidate, int(row["candidate_id"]))
        if c is None:
            raise ValueError(f"unknown candidate {row['candidate_id']}")
        c.label, c.label_source = (1 if raw in GOOD else 0), source
        done += 1
    audit(s, "review", "labels_imported", detail={"labeled": done, "skipped": skipped, "source": source})
    return {"labeled": done, "skipped_blank": skipped}
