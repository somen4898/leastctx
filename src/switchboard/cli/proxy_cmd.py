"""`switchboard proxy` (stub). Owner: worker C."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def register(sub: argparse._SubParsersAction[Any]) -> None:
    sub.add_parser("proxy", help="run the MCP proxy").set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    print("switchboard proxy: not implemented", file=sys.stderr)
    return 2
