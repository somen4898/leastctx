import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp.mcp_config import MCPConfig

from switchboard.mcp_proxy.upstreams import (
    UpstreamConfigError,
    load_upstream,
    read_mcp_config,
    unsupported_reason,
)


def _write(tmp_path: Path, servers: dict[str, Any]) -> Path:
    p = tmp_path / "mcp.json"
    p.write_text(json.dumps({"mcpServers": servers, "extra": 1}))
    return p


def test_selects_one_server(tmp_path: Path) -> None:
    a = {"command": "a"}
    b = {"command": "b", "env": {"K": "v"}}
    p = _write(tmp_path, {"a": a, "b": b})
    result = load_upstream(p, "b")
    assert list(result["mcpServers"]) == ["b"]
    assert result["mcpServers"]["b"]["command"] == "b"


def test_unknown_server_raises(tmp_path: Path) -> None:
    p = _write(tmp_path, {"a": {"command": "a"}})
    with pytest.raises(UpstreamConfigError, match="nope"):
        load_upstream(p, "nope")


def test_stdio_env_inherits_process_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBMCP_TOKEN", "from-shell")
    p = _write(
        tmp_path,
        {
            "own": {"command": "x", "env": {"OWN": "1"}},
            "over": {"command": "x", "env": {"SBMCP_TOKEN": "x"}},
        },
    )
    own = load_upstream(p, "own")["mcpServers"]["own"]["env"]
    assert own["OWN"] == "1"
    assert own["SBMCP_TOKEN"] == "from-shell"
    over = load_upstream(p, "over")["mcpServers"]["over"]["env"]
    assert over["SBMCP_TOKEN"] == "x"


def test_inputs_not_mutated(tmp_path: Path) -> None:
    p = _write(tmp_path, {"s": {"command": "x", "env": {"A": "1"}}})
    before = p.read_text()
    config = read_mcp_config(p)
    load_upstream(p, "s")
    assert p.read_text() == before
    assert config["mcpServers"]["s"]["env"] == {"A": "1"}


def test_http_entry_type_becomes_transport(tmp_path: Path) -> None:
    entry = {"type": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"X": "y"}}
    p = _write(tmp_path, {"h": entry})
    assert load_upstream(p, "h") == {
        "mcpServers": {
            "h": {"transport": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"X": "y"}}
        }
    }


def test_sse_type_accepted_by_fastmcp_config(tmp_path: Path) -> None:
    p = _write(tmp_path, {"s": {"type": "sse", "url": "http://127.0.0.1:9/sse"}})
    target = load_upstream(p, "s")
    assert target["mcpServers"]["s"]["transport"] == "sse"
    assert "type" not in target["mcpServers"]["s"]
    server = MCPConfig.from_dict(target).mcpServers["s"]
    assert server.transport == "sse"


def test_explicit_transport_is_kept(tmp_path: Path) -> None:
    entry = {"type": "http", "transport": "sse", "url": "http://127.0.0.1:9/sse"}
    p = _write(tmp_path, {"s": entry})
    assert load_upstream(p, "s")["mcpServers"]["s"] == entry


def test_non_object_env_raises(tmp_path: Path) -> None:
    p = _write(tmp_path, {"s": {"command": "x", "env": ["A=1"]}})
    with pytest.raises(UpstreamConfigError, match="env"):
        load_upstream(p, "s")


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"url": "u", "auth": "oauth"}, "needs auth"),
        ({"url": "u", "oauth": {}}, "needs auth"),
        ({"foo": 1}, "neither"),
    ],
)
def test_unsupported_entries(tmp_path: Path, entry: dict[str, Any], reason: str) -> None:
    got = unsupported_reason(entry)
    assert got is not None
    assert reason in got
    p = _write(tmp_path, {"s": entry})
    with pytest.raises(UpstreamConfigError, match="s"):
        load_upstream(p, "s")


def test_supported_entries_have_no_reason() -> None:
    assert unsupported_reason({"command": "x"}) is None
    assert unsupported_reason({"url": "u"}) is None


@pytest.mark.parametrize(
    "text", ["", "{", "// c\n{}", "[]", '{"servers": {}}', '{"mcpServers": []}']
)
def test_bad_files_raise(tmp_path: Path, text: str) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(text)
    with pytest.raises(UpstreamConfigError, match=r"mcp\.json"):
        read_mcp_config(p)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(UpstreamConfigError, match=r"absent\.json"):
        read_mcp_config(tmp_path / "absent.json")
