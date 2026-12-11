"""``switchboard`` command line. Subcommands are stubs until their owners fill them in."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchboard")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eval", help="run the eval suite and print the scorecard")
    sub.add_parser("proxy", help="run the MCP proxy")
    sub.add_parser("gateway", help="run the model gateway")
    sub.add_parser("wrap", help="rewrite an MCP config to go through the proxy").add_argument(
        "mcp_config"
    )
    sub.add_parser("unwrap", help="restore a wrapped MCP config").add_argument("mcp_config")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    print(f"switchboard {args.command}: not implemented yet", file=sys.stderr)
    return 1
