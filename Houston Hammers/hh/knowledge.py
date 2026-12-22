"""Team knowledge database: Google Sheets (staff-edited) -> verified tables.

Sheet tabs and columns (header row required, names are case-insensitive):
  Games:    Date, Time, Opponent, Venue, Ticket URL, Broadcast, Result, ID(optional)
  Players:  Name, Number, Position, Instagram, Bio
  Sponsors: Name, Tier, Instagram, Obligations, Disclosure
  FAQs:     Intent, Question, Answer, Keywords, Owner, Verified, Max Age Days
A row that fails validation is skipped and reported; it never corrupts good data.
Rows deleted from the Sheet are deactivated (not deleted)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from hh.audit import audit
from hh.config import Settings
from hh.models import Faq, Game, Player, Sponsor
from hh.util import utcnow

log = logging.getLogger(__name__)


class SheetsClient(Protocol):
    def read_tab(self, name: str) -> list[dict[str, str]]: ...


class GoogleSheetsClient:
    def __init__(self, s: Settings):
        from googleapiclient.discovery import build

        from hh.drive import google_credentials

        self.sheet_id = s.google_sheets_id
        self.svc = build("sheets", "v4", credentials=google_credentials(s), cache_discovery=False)

    def read_tab(self, name: str) -> list[dict[str, str]]:
        resp = self.svc.spreadsheets().values().get(spreadsheetId=self.sheet_id, range=name).execute()
        rows = resp.get("values", [])
        if not rows:
            return []
        header = [h.strip().lower() for h in rows[0]]
        return [{h: (r[i].strip() if i < len(r) else "") for i, h in enumerate(header)} for r in rows[1:] if any(c.strip() for c in r)]


@dataclass
class SyncReport:
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return f"synced={self.counts} errors={len(self.errors)}"


def _parse_dt(date_s: str, time_s: str, tz: str) -> datetime:
    time_s = time_s or "12:00"
    for df in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
        for tf in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p"):
            try:
                local = datetime.strptime(f"{date_s} {time_s}", f"{df} {tf}").replace(tzinfo=ZoneInfo(tz))
                return local.astimezone(timezone.utc).replace(tzinfo=None)
            except ValueError:
                continue
    raise ValueError(f"cannot parse date/time {date_s!r} {time_s!r}")


def _g(row: dict, *names: str) -> str:
    for n in names:
        if row.get(n):
            return row[n]
    return ""


def _sync_games(s: Session, rows: list[dict], tz: str, rep: SyncReport) -> None:
    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):
        try:
            opp = _g(r, "opponent")
            if not opp or not _g(r, "date"):
                raise ValueError("Date and Opponent are required")
            starts = _parse_dt(_g(r, "date"), _g(r, "time"), tz)
            key = _g(r, "id") or f"{starts:%Y-%m-%d}:{opp.lower()}"
        except ValueError as e:
            rep.errors.append(f"Games row {i}: {e}")
            continue
        g = s.scalar(select(Game).where(Game.key == key)) or Game(key=key)
        g.starts_at, g.timezone, g.opponent = starts, tz, opp
        g.venue = _g(r, "venue") or None
        g.ticket_url = _g(r, "ticket url", "tickets") or None
        g.broadcast_info = _g(r, "broadcast") or None
        g.result = _g(r, "result") or None
        g.active, g.verified_at = True, utcnow()
        s.add(g)
        seen.add(key)
    for g in s.scalars(select(Game)):
        if g.key not in seen:
            g.active = False
    rep.counts["games"] = len(seen)


def _sync_simple(s: Session, model, rows: list[dict], rep: SyncReport, label: str, build) -> None:
    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):
        try:
            name, values = build(r)
        except ValueError as e:
            rep.errors.append(f"{label} row {i}: {e}")
            continue
        obj = s.scalar(select(model).where(model.name == name)) if hasattr(model, "name") else None
        obj = obj or model(name=name)
        for k, v in values.items():
            setattr(obj, k, v)
        obj.active = True
        s.add(obj)
        seen.add(name)
    for o in s.scalars(select(model)):
        if o.name not in seen:
            o.active = False
    rep.counts[label.lower()] = len(seen)


def _player(r: dict):
    if not _g(r, "name"):
        raise ValueError("Name is required")
    return _g(r, "name"), dict(number=_g(r, "number") or None, position=_g(r, "position") or None,
                               instagram_handle=_g(r, "instagram").lstrip("@") or None, bio=_g(r, "bio") or None)


def _sponsor(r: dict):
    if not _g(r, "name"):
        raise ValueError("Name is required")
    return _g(r, "name"), dict(tier=_g(r, "tier") or None, instagram_handle=_g(r, "instagram").lstrip("@") or None,
                               obligations=_g(r, "obligations") or None, disclosure_text=_g(r, "disclosure") or None)


def _sync_faqs(s: Session, rows: list[dict], rep: SyncReport) -> None:
    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):
        intent, answer = _g(r, "intent").lower().replace(" ", "_"), _g(r, "answer")
        if not intent or not answer:
            rep.errors.append(f"FAQs row {i}: Intent and Answer are required")
            continue
        verified = None
        if _g(r, "verified"):
            try:
                verified = _parse_dt(_g(r, "verified"), "00:00", "UTC")
            except ValueError:
                rep.errors.append(f"FAQs row {i}: bad Verified date")
                continue
        f = s.scalar(select(Faq).where(Faq.intent == intent)) or Faq(intent=intent)
        f.question, f.answer = _g(r, "question") or intent, answer
        f.keywords = _g(r, "keywords").lower()
        f.owner, f.verified_at = _g(r, "owner") or None, verified
        try:
            f.max_age_days = int(_g(r, "max age days") or 30)
        except ValueError:
            f.max_age_days = 30
        f.active = True
        s.add(f)
        seen.add(intent)
    for f in s.scalars(select(Faq)):
        if f.intent not in seen:
            f.active = False
    rep.counts["faqs"] = len(seen)


def sync_knowledge(s: Session, sheets: SheetsClient, tz: str = "America/Chicago") -> SyncReport:
    rep = SyncReport()
    _sync_games(s, sheets.read_tab("Games"), tz, rep)
    _sync_simple(s, Player, sheets.read_tab("Players"), rep, "Players", _player)
    _sync_simple(s, Sponsor, sheets.read_tab("Sponsors"), rep, "Sponsors", _sponsor)
    _sync_faqs(s, sheets.read_tab("FAQs"), rep)
    audit(s, "sheets", "knowledge_sync", detail={"counts": rep.counts, "errors": rep.errors[:20]})
    s.commit()
    return rep


def faq_is_fresh(f: Faq, now: datetime | None = None) -> bool:
    """A FAQ answer may only be used automatically while verified recently."""
    if not f.active or not f.verified_at:
        return False
    return ((now or utcnow()) - f.verified_at).days <= f.max_age_days


def next_game(s: Session, now: datetime | None = None) -> Game | None:
    return s.scalar(select(Game).where(Game.active, Game.starts_at >= (now or utcnow())).order_by(Game.starts_at).limit(1))
