"""`switchboard wrap` / `switchboard unwrap`: route MCP configs through the proxy."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from switchboard.config import PluginError
from switchboard.mcp_proxy.upstreams import UpstreamConfigError
from switchboard.mcp_proxy.wrap import sidecar_path, unwrap_config, wrap_config

_ERRORS = (UpstreamConfigError, PluginError, ValidationError, yaml.YAMLError, OSError)


def _one_line(exc: BaseException) -> str:
    return "; ".join(str(exc).splitlines())


def register(sub: argparse._SubParsersAction[Any]) -> None:
    wrap = sub.add_parser("wrap", help="rewrite an MCP config to go through the proxy")
    wrap.add_argument("mcp_config", type=Path)
    wrap.add_argument("--config", type=Path, default=None, help="switchboard.yaml")
    wrap.add_argument("--command", default=None, help="switchboard executable (default: PATH)")
    wrap.add_argument(
        "--include-remote", action="store_true", help="also wrap remote (url) servers"
    )
    wrap.set_defaults(func=run_wrap)
    unwrap = sub.add_parser("unwrap", help="restore a wrapped MCP config")
    unwrap.add_argument("mcp_config", type=Path)
    unwrap.set_defaults(func=run_unwrap)


def run_wrap(args: argparse.Namespace) -> int:
    command = args.command or shutil.which("switchboard")
    if command is None:
        print("switchboard wrap: 'switchboard' not found on PATH; pass --command", file=sys.stderr)
        return 2
    if args.config is None:
        print(
            "warning: no --config; the default minimizer policy treats every tool as third_party",
            file=sys.stderr,
        )
    elif not args.config.is_file():
        print(f"switchboard wrap: --config {args.config}: no such file", file=sys.stderr)
        return 2
    if importlib.util.find_spec("fastmcp") is None:
        print(
            "warning: the 'mcp' extra is needed for wrapped servers to start: "
            "pip install 'switchboard[mcp]'",
            file=sys.stderr,
        )
    try:
        report = wrap_config(
            args.mcp_config,
            command=command,
            switchboard_config=args.config,
            include_remote=args.include_remote,
        )
    except _ERRORS as exc:
        print(f"switchboard wrap: {_one_line(exc)}", file=sys.stderr)
        return 2
    for name in report.wrapped:
        print(f"wrapped: {name}", file=sys.stderr)
    for name in report.already:
        print(f"already wrapped: {name}", file=sys.stderr)
    for name, reason in report.skipped:
        print(f"skipped: {name} ({reason})", file=sys.stderr)
    return 0


def run_unwrap(args: argparse.Namespace) -> int:
    try:
        restored = unwrap_config(args.mcp_config)
    except _ERRORS as exc:
        print(f"switchboard unwrap: {_one_line(exc)}", file=sys.stderr)
        return 2
    for name in restored:
        print(f"restored: {name}")
    backup = sidecar_path(args.mcp_config.resolve())
    if backup.exists():
        print(f"switchboard unwrap: backup remains at {backup}", file=sys.stderr)
    return 0
