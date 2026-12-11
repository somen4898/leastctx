"""Rewrite an ``mcp.json`` so each server runs through the proxy, and undo it."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from switchboard.mcp_proxy.upstreams import (
    UpstreamConfigError,
    parse_mcp_config,
    read_mcp_config,
    unsupported_reason,
)

SIDECAR_SUFFIX = ".switchboard.json"


def sidecar_path(config: Path) -> Path:
    return config.with_name(config.name + SIDECAR_SUFFIX)


@dataclass(frozen=True)
class WrapReport:
    wrapped: tuple[str, ...]
    already: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]


def is_wrapped(entry: Mapping[str, Any], sidecar: Path) -> bool:
    """True only for entries ``wrap_config`` wrote: they point at this config's own backup."""
    args = entry.get("args")
    return (
        isinstance(args, list)
        and args[:3] == ["proxy", "mcp", str(sidecar.resolve())]
        and any(isinstance(a, str) and a.startswith("--server=") for a in args[3:])
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dump(data: Mapping[str, Any]) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _read_sidecar(path: Path) -> tuple[dict[str, Any], str, str]:
    data = read_mcp_config(path)
    meta = data.get("switchboard")
    if not isinstance(meta, dict):
        raise UpstreamConfigError(f'{path}: missing "switchboard" object')
    original_text = meta.get("original_text")
    wrapped_sha = meta.get("wrapped_sha256")
    if not isinstance(original_text, str) or not isinstance(wrapped_sha, str):
        raise UpstreamConfigError(
            f"{path}: switchboard.original_text and switchboard.wrapped_sha256 must be strings"
        )
    return data["mcpServers"], original_text, wrapped_sha


def _sidecar_bytes(servers: Mapping[str, Any], original_text: str, wrapped_sha: str) -> bytes:
    return _dump(
        {
            "mcpServers": servers,
            "switchboard": {"original_text": original_text, "wrapped_sha256": wrapped_sha},
        }
    )


_LAUNCH_KEYS = frozenset(
    {"command", "args", "env", "url", "headers", "type", "transport", "cwd", "auth", "oauth"}
)


def wrap_config(
    path: Path,
    *,
    command: str,
    switchboard_config: Path | None = None,
    include_remote: bool = False,
) -> WrapReport:
    path = path.resolve()
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise UpstreamConfigError(f"{path}: cannot read: {type(exc).__name__}") from exc
    config = parse_mcp_config(text, path)
    sidecar = sidecar_path(path)
    resumed = sidecar.exists()
    if resumed:
        saved, kept_text, _ = _read_sidecar(sidecar)
        # A wrap that wrote the backup but not the config leaves the config untouched:
        # treat that as a first wrap so byte-exact restore still works.
        if kept_text and kept_text == text:
            resumed = False
        original_text = "" if resumed else text
    else:
        saved, original_text = {}, text
    saved = dict(saved)

    wrapped: list[str] = []
    already: list[str] = []
    skipped: list[tuple[str, str]] = []
    servers = config["mcpServers"]
    for name, entry in servers.items():
        if not isinstance(entry, dict):
            skipped.append((name, "not an object"))
        elif is_wrapped(entry, sidecar):
            already.append(name)
        elif (reason := unsupported_reason(entry)) is not None:
            skipped.append((name, reason))
        elif "${" in json.dumps(entry):
            skipped.append((name, "uses ${VAR} placeholders the proxy cannot expand"))
        elif "url" in entry and not include_remote:
            skipped.append((name, "remote server; may need login (use --include-remote)"))
        else:
            args = ["proxy", "mcp", str(sidecar.resolve()), f"--server={name}"]
            if switchboard_config is not None:
                args.append(f"--config={switchboard_config.resolve()}")
            new_entry: dict[str, Any] = {"command": command, "args": args}
            new_entry |= {k: v for k, v in entry.items() if k not in _LAUNCH_KEYS}
            if "type" in entry:
                new_entry["type"] = "stdio"
            saved[name] = entry
            servers[name] = new_entry
            wrapped.append(name)

    if wrapped:
        config_bytes = _dump(config)
        _atomic_write(
            sidecar,
            _sidecar_bytes(saved, original_text, "" if resumed else _sha256(config_bytes)),
            0o600,
        )
        _atomic_write(path, config_bytes, _file_mode(path))
    return WrapReport(tuple(wrapped), tuple(already), tuple(skipped))


def _sidecar_matches_original(saved: Mapping[str, Any], original_text: str) -> bool:
    try:
        original = json.loads(original_text)["mcpServers"]
    except (ValueError, KeyError, TypeError):
        return False
    return isinstance(original, dict) and all(
        n in original and original[n] == entry for n, entry in saved.items()
    )


def unwrap_config(path: Path) -> tuple[str, ...]:
    path = path.resolve()
    config = read_mcp_config(path)
    sidecar = sidecar_path(path)
    if not sidecar.exists():
        wrapped = [
            n
            for n, e in config["mcpServers"].items()
            if isinstance(e, dict) and is_wrapped(e, sidecar)
        ]
        if wrapped:
            raise UpstreamConfigError(
                f"{path}: wrapped servers {wrapped} but backup {sidecar} is missing"
            )
        return ()

    saved, original_text, wrapped_sha = _read_sidecar(sidecar)
    servers = config["mcpServers"]
    restored = tuple(
        n
        for n, e in servers.items()
        if n in saved and isinstance(e, dict) and is_wrapped(e, sidecar)
    )
    if not restored:
        return ()
    mode = _file_mode(path)
    if (
        wrapped_sha
        and _sha256(path.read_bytes()) == wrapped_sha
        and _sidecar_matches_original(saved, original_text)
    ):
        _atomic_write(path, original_text.encode("utf-8"), mode)
        sidecar.unlink()
        return restored

    for name in restored:
        servers[name] = saved[name]
    config_bytes = _dump(config)
    _atomic_write(path, config_bytes, mode)
    leftovers = {n: e for n, e in saved.items() if n not in restored}
    if leftovers:
        _atomic_write(
            sidecar,
            _sidecar_bytes(leftovers, "", ""),
            0o600,
        )
    else:
        sidecar.unlink()
    return restored
