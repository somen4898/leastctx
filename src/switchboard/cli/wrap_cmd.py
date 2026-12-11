"""`switchboard wrap` / `switchboard unwrap`: route MCP configs through the proxy."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from switchboard.config import PluginError
from switchboard.mcp_proxy.upstreams import UpstreamConfigError
from switchboard.mcp_proxy.wrap import unwrap_config, wrap_config

_ERRORS = (UpstreamConfigError, PluginError, ValidationError, yaml.YAMLError, OSError)


def register(sub: argparse._SubParsersAction[Any]) -> None:
    wrap = sub.add_parser("wrap", help="rewrite an MCP config to go through the proxy")
    wrap.add_argument("mcp_config", type=Path)
    wrap.add_argument("--config", type=Path, default=None, help="switchboard.yaml")
    wrap.add_argument("--command", default=None, help="switchboard executable (default: PATH)")
    wrap.set_defaults(func=run_wrap)
    unwrap = sub.add_parser("unwrap", help="restore a wrapped MCP config")
    unwrap.add_argument("mcp_config", type=Path)
    unwrap.set_defaults(func=run_unwrap)


def run_wrap(args: argparse.Namespace) -> int:
    command = args.command or shutil.which("switchboard")
    if command is None:
        print("switchboard wrap: 'switchboard' not found on PATH; pass --command", file=sys.stderr)
        return 2
    try:
        report = wrap_config(args.mcp_config, command=command, switchboard_config=args.config)
    except _ERRORS as exc:
        print(f"switchboard wrap: {exc}", file=sys.stderr)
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
        print(f"switchboard unwrap: {exc}", file=sys.stderr)
        return 2
    for name in restored:
        print(f"restored: {name}")
    return 0
