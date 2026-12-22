"""Emergency kill switch. When ON, nothing is published and no auto-replies are sent."""
from __future__ import annotations

from sqlalchemy.orm import Session

from hh.audit import audit
from hh.config import get_tuning
from hh.models import SystemFlag

KILL = "kill_switch"


def kill_switch_on(s: Session) -> bool:
    row = s.get(SystemFlag, KILL)
    if row is None:
        return get_tuning().kill_switch_default
    return row.value == "1"


def set_kill_switch(s: Session, on: bool, actor: str) -> None:
    row = s.get(SystemFlag, KILL)
    if row is None:
        row = SystemFlag(key=KILL)
        s.add(row)
    row.value = "1" if on else "0"
    audit(s, actor, "kill_switch", detail={"on": on})
    s.flush()
