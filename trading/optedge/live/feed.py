"""What just happened, in order. The dashboard listens to this to draw the system at work."""
from __future__ import annotations

import threading
from collections import deque

from .journal import now


class Feed:
    def __init__(self, keep: int = 300): self.items: deque = deque(maxlen=keep); self.n = 0; self.watchers = 0; self._lock = threading.Lock()

    def emit(self, kind: str, **data) -> None:
        with self._lock: self.n += 1; self.items.append({"n": self.n, "at": now(), "kind": kind, **data})

    def after(self, n: int) -> list[dict]:
        with self._lock: return [x for x in self.items if x["n"] > n]

    def newest(self, *kinds: str) -> dict | None:
        with self._lock: return next((x for x in reversed(self.items) if x["kind"] in kinds), None)

    def watch(self, by: int) -> None:
        with self._lock: self.watchers += by
