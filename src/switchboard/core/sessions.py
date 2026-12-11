"""In-memory session store. Sessions (and their pins) expire after 60 minutes idle;
the store holds at most ``max_size`` sessions, evicting the least recently used."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

from switchboard.core.types import Session

DEFAULT_IDLE_TIMEOUT_S = 60 * 60
DEFAULT_MAX_SESSIONS = 10_000


class InMemorySessionStore:
    def __init__(
        self,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_S,
        max_size: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._idle_timeout = idle_timeout
        self._max_size = max_size
        self._clock = clock
        # Ordered by last access, oldest first: expiry and LRU eviction pop from the front.
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, session_id: str) -> Session:
        """Return the live session, or a fresh one if missing or idle too long. Marks it active.

        O(1) amortised: each session is expired or evicted at most once.
        """
        now = self._clock()
        while self._sessions:
            oldest = next(iter(self._sessions.values()))
            if now - oldest.last_active < self._idle_timeout:
                break
            self._sessions.popitem(last=False)
        session = self._sessions.get(session_id)
        if session is None:
            session = Session(session_id=session_id, last_active=now)
            self._sessions[session_id] = session
            while len(self._sessions) > self._max_size:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(session_id)
        session.last_active = now
        return session
