"""Gateway entry: LiteLLM loads ``hook`` from here (``switchboard.gateway.entry.hook``)."""

from __future__ import annotations

import os
from pathlib import Path

from switchboard.config import load_config, load_router, load_tool_selector
from switchboard.core import InMemorySessionStore, JsonlTraceSink
from switchboard.core.hashing import load_salt
from switchboard.core.types import TraceEvent
from switchboard.gateway.env import CONFIG_ENV, TRACE_ENV
from switchboard.gateway.hook import SwitchboardHook, warn_once
from switchboard.gateway.providers import search_family
from switchboard.tools.selector import FallbackToolSelector


def build_hook(config_path: Path, trace_path: Path) -> SwitchboardHook:
    cfg = load_config(config_path)
    selector = load_tool_selector(cfg.plugins.tool_selector, cfg)
    sink = JsonlTraceSink(trace_path)
    if isinstance(selector, FallbackToolSelector):
        sink.emit(
            TraceEvent.now("-", "gateway.warning", {"kind": "experimental_fallback_selector"})
        )
        warn_once(
            "experimental_fallback_selector",
            "the fallback tool selector is experimental and needs an MCP proxy that serves "
            "search_tools and call_tool; the gateway does not execute them",
        )
    return SwitchboardHook(
        router=load_router(cfg.plugins.router, cfg),
        selector=selector,
        store=InMemorySessionStore(),
        sink=sink,
        model_families={m: search_family(m) for m in cfg.router.tiers.values()},
        salt=load_salt(),
    )


hook = build_hook(
    Path(os.environ.get(CONFIG_ENV, "switchboard.yaml")),
    Path(os.environ.get(TRACE_ENV, "switchboard-trace.jsonl")),
)
