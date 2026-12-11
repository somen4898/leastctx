"""`switchboard eval` (stub). Owner: worker A."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def register(sub: argparse._SubParsersAction[Any]) -> None:
    sub.add_parser("eval", help="run the eval suite and print the scorecard").set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    print("switchboard eval: not implemented", file=sys.stderr)
    return 2
