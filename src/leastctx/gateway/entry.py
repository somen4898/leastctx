"""Gateway entry: LiteLLM loads ``hook`` from here (``leastctx.gateway.entry.hook``)."""

from __future__ import annotations

import os
from pathlib import Path

from leastctx.config import load_config, load_router, load_tool_selector
from leastctx.core import InMemorySessionStore, JsonlTraceSink
from leastctx.core.hashing import load_salt
from leastctx.core.types import TraceEvent
from leastctx.gateway.env import CONFIG_ENV, TRACE_ENV
from leastctx.gateway.hook import LeastctxHook, warn_once
from leastctx.gateway.providers import search_family
from leastctx.tools.selector import FallbackToolSelector


def build_hook(config_path: Path, trace_path: Path) -> LeastctxHook:
    cfg = load_config(config_path)
    selector = load_tool_selector(cfg.plugins.tool_selector, cfg)
    sink = JsonlTraceSink(trace_path)
    if isinstance(selector, FallbackToolSelector) and warn_once(
        "experimental_fallback_selector",
        "the fallback tool selector is experimental and needs an MCP proxy that serves "
        "search_tools and call_tool; the gateway does not execute them",
    ):
        sink.emit(
            TraceEvent.now("-", "gateway.warning", {"kind": "experimental_fallback_selector"})
        )
    return LeastctxHook(
        router=load_router(cfg.plugins.router, cfg),
        selector=selector,
        store=InMemorySessionStore(),
        sink=sink,
        model_families={m: search_family(m) for m in cfg.router.tiers.values()},
        salt=load_salt(),
    )


hook = build_hook(
    Path(os.environ.get(CONFIG_ENV, "leastctx.yaml")),
    Path(os.environ.get(TRACE_ENV, "leastctx-trace.jsonl")),
)
