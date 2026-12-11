"""`switchboard gateway` (stub). Owner: worker D."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def register(sub: argparse._SubParsersAction[Any]) -> None:
    sub.add_parser("gateway", help="run the model gateway").set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    print("switchboard gateway: not implemented", file=sys.stderr)
    return 2
