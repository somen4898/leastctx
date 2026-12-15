from __future__ import annotations

import socket
from typing import Any

import pytest


def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any outbound socket connection fail the test."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"off-box network call attempted: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
