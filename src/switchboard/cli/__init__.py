"""``switchboard`` command line. Each subcommand lives in its own module with a
``register(subparsers)`` function that sets ``func`` via ``set_defaults``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from switchboard.cli import eval_cmd, gateway_cmd, proxy_cmd, wrap_cmd

COMMAND_MODULES = (eval_cmd, proxy_cmd, gateway_cmd, wrap_cmd)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchboard")
    sub = parser.add_subparsers(dest="command", required=True)
    for module in COMMAND_MODULES:
        module.register(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result: int = args.func(args)
    return result
