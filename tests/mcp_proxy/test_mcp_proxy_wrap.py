import json
import stat
from pathlib import Path
from typing import Any

import pytest

from switchboard.mcp_proxy.upstreams import UpstreamConfigError, load_upstream
from switchboard.mcp_proxy.wrap import (
    is_wrapped,
    sidecar_path,
    unwrap_config,
    wrap_config,
)

ORIG_TEXT = """{
    "other": 1,
    "mcpServers": {
        "fs": {"command": "npx", "args": ["fs"], "env": {"K": "v"}},
        "web": {"type": "http", "url": "http://127.0.0.1:9/mcp"},
        "cloud": {"url": "https://x", "auth": "oauth"}
    }
}
"""
FS = {"command": "npx", "args": ["fs"], "env": {"K": "v"}}
WEB = {"type": "http", "url": "http://127.0.0.1:9/mcp"}
CLOUD = {"url": "https://x", "auth": "oauth"}


def _cfg(tmp_path: Path, text: str = ORIG_TEXT) -> Path:
    p = tmp_path / "mcp.json"
    p.write_text(text)
    return p


def _load(p: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(p.read_text())
    return data


def test_wrap_rewrites_supported_entries(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.chmod(0o640)
    report = wrap_config(cfg, command="switchboard")
    sidecar = sidecar_path(cfg)
    assert sidecar.name == "mcp.json.switchboard.json"
    assert report.wrapped == ("fs", "web")
    assert report.skipped == (("cloud", "needs OAuth"),)
    data = _load(cfg)
    assert list(data) == ["other", "mcpServers"]
    servers = data["mcpServers"]
    assert servers["fs"] == {
        "command": "switchboard",
        "args": ["proxy", "mcp", str(sidecar.resolve()), "--server", "fs"],
    }
    assert servers["web"]["type"] == "stdio"
    assert is_wrapped(servers["web"])
    assert servers["cloud"] == CLOUD
    assert not is_wrapped(servers["cloud"])
    assert _load(sidecar)["mcpServers"] == {"fs": FS, "web": WEB}
    assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o640
    assert cfg.read_text().endswith("}\n")


def test_wrap_passes_switchboard_config(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    sb = tmp_path / "sb.toml"
    wrap_config(cfg, command="switchboard", switchboard_config=sb)
    args = _load(cfg)["mcpServers"]["fs"]["args"]
    assert args[-2:] == ["--config", str(sb.resolve())]


def test_wrap_is_idempotent(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    before = (cfg.read_bytes(), sidecar_path(cfg).read_bytes())
    report = wrap_config(cfg, command="switchboard")
    assert report.wrapped == ()
    assert report.already == ("fs", "web")
    assert (cfg.read_bytes(), sidecar_path(cfg).read_bytes()) == before


def test_unwrap_restores_byte_for_byte(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    assert unwrap_config(cfg) == ("fs", "web")
    assert cfg.read_text() == ORIG_TEXT
    assert not sidecar_path(cfg).exists()


def test_unwrap_keeps_later_edits(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    data = _load(cfg)
    data["mcpServers"]["new"] = {"command": "n"}
    data["other"] = 2
    cfg.write_text(json.dumps(data))
    assert unwrap_config(cfg) == ("fs", "web")
    result = _load(cfg)
    assert result["mcpServers"]["fs"] == FS
    assert result["mcpServers"]["web"] == WEB
    assert result["mcpServers"]["new"] == {"command": "n"}
    assert result["other"] == 2
    assert not sidecar_path(cfg).exists()


def test_rewrap_wraps_new_server_only(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    data = _load(cfg)
    data["mcpServers"]["new"] = {"command": "n"}
    cfg.write_text(json.dumps(data))
    report = wrap_config(cfg, command="switchboard")
    assert report.wrapped == ("new",)
    assert report.already == ("fs", "web")
    sidecar = _load(sidecar_path(cfg))
    assert sidecar["switchboard"] == {"original_text": "", "wrapped_sha256": ""}
    assert set(sidecar["mcpServers"]) == {"fs", "web", "new"}


def test_unwrap_without_wrap_is_noop(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert unwrap_config(cfg) == ()
    assert cfg.read_text() == ORIG_TEXT


def test_unwrap_missing_sidecar_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    sidecar_path(cfg).unlink()
    before = cfg.read_bytes()
    with pytest.raises(UpstreamConfigError):
        unwrap_config(cfg)
    assert cfg.read_bytes() == before


def test_unwrap_malformed_sidecar_raises_untouched(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    side = sidecar_path(cfg)
    side.write_text(json.dumps({"mcpServers": {}, "switchboard": {"original_text": 1}}))
    before = (cfg.read_bytes(), side.read_bytes())
    with pytest.raises(UpstreamConfigError):
        unwrap_config(cfg)
    assert (cfg.read_bytes(), side.read_bytes()) == before


@pytest.mark.parametrize("text", ["// c\n{}", "{", '{"servers": {}}'])
def test_wrap_rejects_bad_file_untouched(tmp_path: Path, text: str) -> None:
    cfg = _cfg(tmp_path, text)
    with pytest.raises(UpstreamConfigError):
        wrap_config(cfg, command="switchboard")
    assert cfg.read_text() == text
    assert not sidecar_path(cfg).exists()


def test_sidecar_feeds_load_upstream(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    entry = load_upstream(sidecar_path(cfg), "fs")["mcpServers"]["fs"]
    assert entry["command"] == "npx"
    assert entry["args"] == ["fs"]


def test_unwrap_after_edit_and_rewrap_keeps_edits(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    data = _load(cfg)
    data["mcpServers"]["new"] = {"command": "n"}
    data["other"] = 2
    cfg.write_text(json.dumps(data))
    wrap_config(cfg, command="switchboard")
    assert unwrap_config(cfg) == ("fs", "web", "new")
    result = _load(cfg)
    assert result["mcpServers"]["new"] == {"command": "n"}
    assert result["other"] == 2
    assert result["mcpServers"]["fs"] == FS
    assert result["mcpServers"]["web"] == WEB


def test_second_unwrap_after_partial_is_noop(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    wrap_config(cfg, command="switchboard")
    data = _load(cfg)
    del data["mcpServers"]["fs"]
    cfg.write_text(json.dumps(data))
    assert unwrap_config(cfg) == ("web",)
    before = cfg.read_bytes()
    assert unwrap_config(cfg) == ()
    assert cfg.read_bytes() == before
    assert "fs" not in _load(cfg)["mcpServers"]


def test_wrap_follows_symlink(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    target = real / "mcp.json"
    target.write_text(ORIG_TEXT)
    link = tmp_path / "mcp.json"
    link.symlink_to(target)
    wrap_config(link, command="switchboard")
    assert link.is_symlink()
    assert is_wrapped(_load(target)["mcpServers"]["fs"])
    assert sidecar_path(target).exists()
    unwrap_config(link)
    assert link.is_symlink()
    assert target.read_text() == ORIG_TEXT
