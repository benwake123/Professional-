"""Everything the live system remembers, in one SQLite file (state/journal.db): settings, trades, daily account value, signals and a log."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .clock import ET

SCHEMA = """
create table if not exists settings (key text primary key, value text not null);
create table if not exists trades (
  id integer primary key autoincrement, account text not null, sym text not null, engine text not null, score real,
  status text not null,                         -- opening, open, closing, closed, void
  opened text not null, opened_at text not null, closed text, closed_at text,
  contracts integer not null, entry real not null, maxloss real not null, unit real not null,   -- per share, after fees
  exit real, pnl real, reason text, data text not null);
create table if not exists equity (account text not null, day text not null, value real not null, primary key (account, day));
create table if not exists signals (session text not null, sym text not null, engine text not null, score real not null, action text not null, data text not null, primary key (session, sym));
create table if not exists log (id integer primary key autoincrement, at text not null, level text not null, text text not null);
"""
DEFAULTS = {"account": "builtin", "start": 100_000.0, "level": "standard", "auto": True, "min_hold": 1}
COLS = ("account", "sym", "engine", "score", "status", "opened", "opened_at", "closed", "closed_at", "contracts", "entry", "maxloss", "unit", "exit", "pnl", "reason")


def now() -> str:
    return datetime.now(ET).isoformat(timespec="seconds")


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10); db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    # settings
    def get(self, key: str, default=None):
        with self._db() as db:
            r = db.execute("select value from settings where key = ?", (key,)).fetchone()
        return json.loads(r["value"]) if r else DEFAULTS.get(key, default)

    def set(self, key: str, value) -> None:
        with self._db() as db:
            db.execute("insert into settings values (?, ?) on conflict(key) do update set value = excluded.value", (key, json.dumps(value)))

    # trades
    def add_trade(self, **t) -> int:
        """`t` holds the table columns plus anything else worth keeping, which goes into `data`."""
        row = {c: t.pop(c, None) for c in COLS}; row["opened_at"] = row["opened_at"] or now()
        with self._db() as db:
            return db.execute(f"insert into trades ({', '.join(COLS)}, data) values ({', '.join('?' * len(COLS))}, ?)", (*row.values(), json.dumps(t))).lastrowid

    def update_trade(self, tid: int, **t) -> None:
        cols = {c: t.pop(c) for c in COLS if c in t}
        with self._db() as db:
            if t:
                d = json.loads(db.execute("select data from trades where id = ?", (tid,)).fetchone()["data"]); cols["data"] = json.dumps(d | t)
            db.execute(f"update trades set {', '.join(f'{c} = ?' for c in cols)} where id = ?", (*cols.values(), tid))

    @staticmethod
    def _trade(r) -> dict:
        d = dict(r); return json.loads(d.pop("data")) | d

    def trade(self, tid: int) -> dict | None:
        with self._db() as db:
            r = db.execute("select * from trades where id = ?", (tid,)).fetchone()
        return self._trade(r) if r else None

    def trades(self, account: str, *status: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute("select * from trades where account = ? order by id", (account,)).fetchall()
        return [self._trade(r) for r in rows if not status or r["status"] in status]

    # account value, signals, log
    def save_equity(self, account: str, day: str, value: float) -> None:
        with self._db() as db:
            db.execute("insert into equity values (?, ?, ?) on conflict(account, day) do update set value = excluded.value", (account, day, value))

    def equity(self, account: str) -> list[dict]:
        with self._db() as db:
            return [{"d": r["day"], "v": r["value"]} for r in db.execute("select day, value from equity where account = ? order by day", (account,))]

    def save_signal(self, session: str, sym: str, engine: str, score: float, action: str, data: dict) -> None:
        with self._db() as db:
            db.execute("insert into signals values (?, ?, ?, ?, ?, ?) on conflict(session, sym) do update set engine = excluded.engine, score = excluded.score, action = excluded.action, data = excluded.data", (session, sym, engine, score, action, json.dumps(data)))

    def signals(self, n: int = 60) -> list[dict]:
        with self._db() as db:
            return [dict(r) | {"data": json.loads(r["data"])} for r in db.execute("select * from signals order by session desc, sym desc limit ?", (n,))]

    def note(self, text: str, level: str = "info") -> None:
        with self._db() as db:
            db.execute("insert into log (at, level, text) values (?, ?, ?)", (now(), level, text)); db.execute("delete from log where id <= (select max(id) - 2000 from log)")

    def notes(self, n: int = 40) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("select at, level, text from log order by id desc limit ?", (n,))]
