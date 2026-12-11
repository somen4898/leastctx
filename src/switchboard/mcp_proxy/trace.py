"""Append-only JSONL trace sink safe for concurrent writers."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path

from switchboard.core.hashing import config_dir
from switchboard.core.types import TraceEvent


class AppendJsonlSink:
    def __init__(self, path: Path) -> None:
        self._path = path

    def emit(self, event: TraceEvent) -> None:
        data = (json.dumps(asdict(event), sort_keys=True) + "\n").encode("utf-8")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)


def default_trace_path(server: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", server)
    return config_dir() / "traces" / f"mcp-proxy-{safe}.jsonl"
