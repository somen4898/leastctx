"""Load a single upstream server entry from an ``mcp.json`` file."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_REMOTE_TRANSPORTS = ("http", "streamable-http", "sse")


class UpstreamConfigError(ValueError):
    """The mcp.json file or the requested server entry is unusable."""


def parse_mcp_config(text: str, path: Path) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise UpstreamConfigError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("mcpServers"), dict):
        raise UpstreamConfigError(f'{path}: expected a JSON object with an "mcpServers" object')
    return data


def read_mcp_config(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UpstreamConfigError(f"{path}: cannot read: {exc}") from exc
    return parse_mcp_config(text, path)


def unsupported_reason(entry: Mapping[str, Any]) -> str | None:
    if "auth" in entry or "oauth" in entry:
        return "needs auth"
    if "command" not in entry and "url" not in entry:
        return "neither command nor url"
    return None


def load_upstream(path: Path, server: str) -> dict[str, Any]:
    servers = read_mcp_config(path)["mcpServers"]
    if server not in servers:
        raise UpstreamConfigError(f"{path}: no server named {server!r}")
    entry = servers[server]
    if not isinstance(entry, dict):
        raise UpstreamConfigError(f"{path}: server {server!r} is not an object")
    if (reason := unsupported_reason(entry)) is not None:
        raise UpstreamConfigError(f"{path}: server {server!r} unsupported: {reason}")
    entry = dict(entry)
    if "command" in entry:
        env = entry.get("env", {})
        if not isinstance(env, dict):
            raise UpstreamConfigError(f"{path}: server {server!r}: env must be an object")
        entry["env"] = dict(os.environ) | env
    elif "type" in entry and "transport" not in entry and entry["type"] in _REMOTE_TRANSPORTS:
        entry["transport"] = entry.pop("type")
    return {"mcpServers": {server: entry}}
