import json
import os
import stat
from dataclasses import asdict
from pathlib import Path

import pytest

from switchboard.core import TraceEvent, TraceSink
from switchboard.mcp_proxy.trace import AppendJsonlSink, default_trace_path


def test_one_line_per_event(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "t.jsonl"
    sink = AppendJsonlSink(path)
    assert isinstance(sink, TraceSink)
    events = [TraceEvent.now("s", f"stage{i}", {"i": i}) for i in range(3)]
    for e in events:
        sink.emit(e)
    lines = path.read_text().splitlines()
    assert [json.loads(line) for line in lines] == [asdict(e) for e in events]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_single_write_per_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_write = os.write

    def counting_write(fd: int, data: bytes) -> int:
        calls.append(len(data))
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", counting_write)
    path = tmp_path / "t.jsonl"
    AppendJsonlSink(path).emit(TraceEvent.now("s", "big", {"blob": "x" * 200_000}))
    assert len(calls) == 1
    assert calls[0] == path.stat().st_size


def test_default_trace_path_per_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path))
    assert default_trace_path("git hub/x") == tmp_path / "traces" / "mcp-proxy-git_hub_x.jsonl"
