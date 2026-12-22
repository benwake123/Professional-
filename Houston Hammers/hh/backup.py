"""Backup / restore of the database (SQLite file copy via the online backup API; PostgreSQL via pg_dump)."""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

from hh.config import PROJECT_ROOT, Settings


def _sqlite_path(url: str) -> Path:
    rel = url[len("sqlite:///"):]
    return Path(rel) if Path(rel).is_absolute() else PROJECT_ROOT / rel


def backup(st: Settings, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    if st.database_url.startswith("sqlite:///"):
        out = dest_dir / f"hh-{stamp}.sqlite3"
        src = sqlite3.connect(_sqlite_path(st.database_url))
        dst = sqlite3.connect(out)
        with dst:
            src.backup(dst)           # consistent even while the app is writing
        src.close(), dst.close()
        return out
    if shutil.which("pg_dump"):
        out = dest_dir / f"hh-{stamp}.sql"
        url = st.database_url.replace("postgresql+psycopg://", "postgresql://")
        subprocess.run(["pg_dump", "--no-owner", "-f", str(out), url], check=True)
        return out
    raise RuntimeError("pg_dump not found; use your database provider's snapshot feature")


def restore(st: Settings, backup_file: Path) -> None:
    if not st.database_url.startswith("sqlite:///"):
        raise RuntimeError("restore is automated for SQLite only; for PostgreSQL use psql / provider restore")
    target = _sqlite_path(st.database_url)
    check = sqlite3.connect(backup_file)
    ok = check.execute("PRAGMA integrity_check").fetchone()[0]
    check.close()
    if ok != "ok":
        raise RuntimeError(f"backup failed integrity check: {ok}")
    if target.exists():
        shutil.copy(target, target.with_suffix(".before-restore"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(backup_file, target)
