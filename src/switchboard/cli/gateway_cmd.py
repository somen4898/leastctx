"""``switchboard gateway``: validate switchboard.yaml, write the LiteLLM config, exec the proxy."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from switchboard.config import load_config
from switchboard.config.registry import (
    ROUTER_GROUP,
    TOOL_SELECTOR_GROUP,
    PluginError,
    resolve,
)
from switchboard.gateway.env import CONFIG_ENV, TRACE_ENV
from switchboard.tools.selector import FallbackToolSelector

FALLBACK_WARNING = (
    "switchboard gateway: warning: the fallback tool selector is experimental and needs an MCP "
    "proxy that serves search_tools and call_tool; the gateway does not execute them"
)
GENERATED_NAME = ".switchboard-litellm.yaml"


def register(sub: argparse._SubParsersAction[Any]) -> None:
    p = sub.add_parser(
        "gateway",
        help="run the model gateway",
        description="Run the model gateway: validate switchboard.yaml, write the LiteLLM config "
        "and start the proxy.",
        epilog="plugins.tool_selector options: 'provider' (default: native tool search, or "
        "passthrough) and the experimental 'switchboard.tools.selector:FallbackToolSelector'.",
    )
    p.add_argument("--config", default="switchboard.yaml")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4000)
    p.add_argument("--trace", default="switchboard-trace.jsonl")
    p.add_argument("--write-config", metavar="PATH", help="write the LiteLLM YAML and exit")
    p.set_defaults(func=run)


def _fail(message: str) -> int:
    print(f"switchboard gateway: {' '.join(message.split())}", file=sys.stderr)
    return 2


def _find_litellm(env: dict[str, str]) -> str | None:
    found = shutil.which("litellm", path=env.get("PATH"))
    if found:
        return found
    sibling = Path(sys.executable).parent / "litellm"
    return str(sibling) if sibling.is_file() else None


def run(
    args: argparse.Namespace,
    exec_fn: Callable[[str, list[str], dict[str, str]], None] = os.execvpe,
) -> int:
    from switchboard.gateway.config_gen import GATEWAY_ENV, write_litellm_config

    config_path = Path(args.config).resolve()
    trace_path = Path(args.trace).resolve()
    if not args.write_config and not os.environ.get("LITELLM_MASTER_KEY"):
        return _fail("set LITELLM_MASTER_KEY (clients send it as their API key)")
    try:
        cfg = load_config(config_path)
        resolve(cfg.plugins.router, ROUTER_GROUP)
        selector = resolve(cfg.plugins.tool_selector, TOOL_SELECTOR_GROUP)
        if selector is FallbackToolSelector:
            print(FALLBACK_WARNING, file=sys.stderr)
        if args.write_config:
            write_litellm_config(cfg, Path(args.write_config))
            return 0
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        generated = trace_path.parent / GENERATED_NAME
        write_litellm_config(cfg, generated)
    except (OSError, yaml.YAMLError, ValidationError, ValueError, PluginError) as exc:
        return _fail(f"{config_path}: {exc}")

    env = (
        dict(os.environ) | GATEWAY_ENV | {CONFIG_ENV: str(config_path), TRACE_ENV: str(trace_path)}
    )
    litellm = _find_litellm(env)
    if litellm is None:
        return _fail(
            "litellm not found; install the gateway extra (pip install 'switchboard[gateway]')"
        )
    argv = ["litellm", "--config", str(generated), "--host", args.host, "--port", str(args.port)]
    exec_fn(litellm, argv, env)
    return 0
