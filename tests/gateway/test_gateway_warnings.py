from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
    )
    from switchboard.gateway.hook import reset_warnings


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path / "sbconfig"))
    reset_warnings()


def _config(tmp_path: Path, selector: str) -> Path:
    path = tmp_path / "switchboard.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "router": {"tiers": {"simple": "anthropic/claude-haiku-4-5"}},
                "plugins": {"router": "tiered", "tool_selector": selector},
            }
        )
    )
    return path


def _entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # entry builds its module-level hook at import, so it needs a valid config first.
    monkeypatch.setenv("SWITCHBOARD_CONFIG", str(_config(tmp_path, "provider")))
    monkeypatch.setenv("SWITCHBOARD_TRACE", str(tmp_path / "import-trace.jsonl"))
    from switchboard.gateway import entry

    importlib.reload(entry)
    reset_warnings()
    return entry


def _events(trace: Path) -> list[dict[str, object]]:
    if not trace.exists():
        return []
    return [json.loads(line) for line in trace.read_text().splitlines() if line]


def test_fallback_selector_warns_to_trace_and_stderr_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(tmp_path, monkeypatch)
    capsys.readouterr()
    cfg, trace = (
        _config(tmp_path, "switchboard.tools.selector:FallbackToolSelector"),
        tmp_path / "trace.jsonl",
    )
    entry.build_hook(cfg, trace)
    entry.build_hook(cfg, trace)
    warnings_ = [e for e in _events(trace) if e["stage"] == "gateway.warning"]
    assert len(warnings_) == 1
    assert warnings_[0]["session_id"] == "-"
    assert warnings_[0]["payload"] == {"kind": "experimental_fallback_selector"}
    err = capsys.readouterr().err
    assert err == (
        "switchboard gateway: warning: the fallback tool selector is experimental and needs "
        "an MCP proxy that serves search_tools and call_tool; the gateway does not execute "
        "them\n"
    )


def test_provider_selector_does_not_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(tmp_path, monkeypatch)
    capsys.readouterr()
    trace = tmp_path / "trace.jsonl"
    entry.build_hook(_config(tmp_path, "provider"), trace)
    assert _events(trace) == []
    assert capsys.readouterr().err == ""
