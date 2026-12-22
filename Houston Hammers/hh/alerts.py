"""Tell humans when something needs attention (SMS to staff)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from hh.approvals import Outbound
from hh.config import Settings
from hh.util import normalize_phone


def staff_alert(st: Settings, text: str) -> list[Outbound]:
    nums = {normalize_phone(p) for p in st.escalation_numbers}
    return [Outbound(n, f"[HH alert] {text}"[:600], "alert") for n in sorted(x for x in nums if x)]
