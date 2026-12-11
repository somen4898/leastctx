"""In-memory session store. Sessions (and their pins) expire after 60 minutes idle."""

from __future__ import annotations

import time
from collections.abc import Callable

from switchboard.core.types import Session

DEFAULT_IDLE_TIMEOUT_S = 60 * 60


class InMemorySessionStore:
    def __init__(
        self,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._idle_timeout = idle_timeout
        self._clock = clock
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        """Return the live session, or a fresh one if missing or idle too long. Marks it active."""
        now = self._clock()
        self._sessions = {
            sid: s for sid, s in self._sessions.items() if now - s.last_active < self._idle_timeout
        }
        session = self._sessions.get(session_id)
        if session is None:
            session = Session(session_id=session_id, last_active=now)
            self._sessions[session_id] = session
        session.last_active = now
        return session
