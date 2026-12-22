"""Inbound SMS command router. Only allow-listed numbers are ever answered."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Callable

from sqlalchemy.orm import Session

from hh import approvals
from hh.approvals import Outbound
from hh.audit import audit
from hh.config import Settings
from hh.util import normalize_phone

CMD_RE = re.compile(r"^\s*(?P<cmd>[A-Za-z]+)\s*#?(?P<id>\d{4,})?\s*(?P<rest>.*)$", re.S)
HELP = ("Commands: APPROVE <id>, REJECT <id> [reason], HOLD <id>, EDIT <id> <new caption>, STATUS. "
        "Example: APPROVE 1042")

# Later weeks register extra commands (e.g. REPLY) here: fn(session, phone, id, rest, settings, now) -> list[Outbound]
Extra = Callable[[Session, str, int | None, str, Settings, datetime | None], list[Outbound]]
EXTRA_COMMANDS: dict[str, tuple[Extra, str]] = {}  # name -> (handler, who) where who in {"approver","staff"}


def parse(body: str) -> tuple[str, int | None, str] | None:
    m = CMD_RE.match(body or "")
    if not m:
        return None
    return m["cmd"].upper(), (int(m["id"]) if m["id"] else None), m["rest"].strip()


def _status(s: Session, phone: str) -> list[Outbound]:
    from sqlalchemy import select

    from hh.models import Draft

    rows = s.scalars(select(Draft).where(Draft.status.in_(("pending", "held"))).order_by(Draft.id)).all()
    if not rows:
        return [Outbound(phone, "No drafts are waiting for approval.")]
    return [Outbound(phone, "Waiting: " + "; ".join(f"#{d.code} ({d.status}, {len(approvals.approvals_for(s, d))}/2)" for d in rows))]


def handle_inbound(s: Session, from_phone: str, body: str, st: Settings, now: datetime | None = None) -> list[Outbound]:
    phone = normalize_phone(from_phone)
    approvers = approvals.approver_map(st)
    staff = {normalize_phone(p) for p in st.escalation_numbers} | set(approvers)
    if phone not in approvers and phone not in staff:
        audit(s, "unknown", "sms_rejected_sender", subject=str(from_phone)[-4:])
        return []  # never reveal the system to unknown numbers
    parsed = parse(body)
    if parsed is None:
        return [Outbound(phone, HELP)]
    cmd, code, rest = parsed
    is_approver = phone in approvers

    if cmd in EXTRA_COMMANDS:
        fn, who = EXTRA_COMMANDS[cmd]
        if who == "approver" and not is_approver:
            return [Outbound(phone, "Not authorised for that command.")]
        return fn(s, phone, code, rest, st, now)

    if cmd in ("HELP", "?"):
        return [Outbound(phone, HELP)]
    if cmd in ("APPROVE", "YES", "REJECT", "NO", "HOLD", "EDIT", "STATUS") and not is_approver:
        return [Outbound(phone, "Not authorised for that command.")]
    if cmd == "STATUS":
        return _status(s, phone)
    if cmd in ("APPROVE", "YES", "REJECT", "NO", "HOLD", "EDIT"):
        if code is None:
            return [Outbound(phone, f"Include the draft ID, e.g. {cmd} 1042")]
        d = approvals.get_by_code(s, code)
        if d is None:
            return [Outbound(phone, f"No draft #{code}.")]
        if cmd in ("APPROVE", "YES"):
            res = approvals.approve(s, d, phone, st, body, now)
        elif cmd in ("REJECT", "NO"):
            res = approvals.reject(s, d, phone, st, rest, body, now)
        elif cmd == "HOLD":
            res = approvals.hold(s, d, phone, st, now)
        else:
            res = approvals.edit(s, d, phone, st, rest, now)
        return res.outbound
    return [Outbound(phone, HELP)]
