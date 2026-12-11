"""`switchboard wrap` / `switchboard unwrap` (stub). Owner: worker C."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def register(sub: argparse._SubParsersAction[Any]) -> None:
    wrap = sub.add_parser("wrap", help="rewrite an MCP config to go through the proxy")
    wrap.add_argument("mcp_config")
    wrap.set_defaults(func=run_wrap)
    unwrap = sub.add_parser("unwrap", help="restore a wrapped MCP config")
    unwrap.add_argument("mcp_config")
    unwrap.set_defaults(func=run_unwrap)


def run_wrap(args: argparse.Namespace) -> int:
    print("switchboard wrap: not implemented", file=sys.stderr)
    return 2


def run_unwrap(args: argparse.Namespace) -> int:
    print("switchboard unwrap: not implemented", file=sys.stderr)
    return 2
