"""`switchboard proxy mcp`: run a minimizing MCP proxy over stdio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from switchboard.config import PluginError, SwitchboardConfig, load_config, load_minimizer
from switchboard.mcp_proxy.trace import AppendJsonlSink, default_trace_path
from switchboard.mcp_proxy.upstreams import UpstreamConfigError, load_upstream


def register(sub: argparse._SubParsersAction[Any]) -> None:
    proxy = sub.add_parser("proxy", help="run a proxy")
    proxy_sub = proxy.add_subparsers(dest="proxy_kind", required=True)
    mcp = proxy_sub.add_parser("mcp", help="proxy one server from an MCP config over stdio")
    mcp.add_argument("mcp_config", type=Path)
    mcp.add_argument("--server", required=True)
    mcp.add_argument("--config", type=Path, default=None, help="switchboard.yaml")
    mcp.add_argument("--trace", type=Path, default=None, help="JSONL trace path")
    mcp.set_defaults(func=run_mcp)


def _is_mcp_module(name: str | None) -> bool:
    return name is not None and (
        name in ("fastmcp", "mcp", "mcp_types") or name.startswith(("fastmcp.", "mcp."))
    )


def run_mcp(args: argparse.Namespace) -> int:
    try:
        from switchboard.mcp_proxy.server import build_proxy
    except ModuleNotFoundError as exc:
        if not _is_mcp_module(exc.name):
            raise
        print(
            "switchboard proxy mcp needs the 'mcp' extra: pip install 'switchboard[mcp]'",
            file=sys.stderr,
        )
        return 2
    try:
        target = load_upstream(args.mcp_config, args.server)
        cfg = load_config(args.config) if args.config else SwitchboardConfig()
        minimizer = load_minimizer(cfg.plugins.minimizer, cfg)
        sink = AppendJsonlSink(args.trace or default_trace_path(args.server))
        proxy = build_proxy(target, server=args.server, minimizer=minimizer, config=cfg, sink=sink)
        proxy.run(transport="stdio", show_banner=False)
    except (UpstreamConfigError, PluginError, ValidationError, yaml.YAMLError, OSError) as exc:
        print(f"switchboard proxy mcp: {'; '.join(str(exc).splitlines())}", file=sys.stderr)
        return 2
    return 0
