"""Gateway entry: LiteLLM loads ``hook`` from here (``switchboard.gateway.entry.hook``)."""

from __future__ import annotations

import os
from pathlib import Path

from switchboard.config import load_config, load_router, load_tool_selector
from switchboard.core import InMemorySessionStore, JsonlTraceSink
from switchboard.core.hashing import load_salt
from switchboard.gateway.env import CONFIG_ENV, TRACE_ENV
from switchboard.gateway.hook import SwitchboardHook
from switchboard.gateway.providers import search_family


def build_hook(config_path: Path, trace_path: Path) -> SwitchboardHook:
    cfg = load_config(config_path)
    return SwitchboardHook(
        router=load_router(cfg.plugins.router, cfg),
        selector=load_tool_selector(cfg.plugins.tool_selector, cfg),
        store=InMemorySessionStore(),
        sink=JsonlTraceSink(trace_path),
        model_families={m: search_family(m) for m in cfg.router.tiers.values()},
        salt=load_salt(),
    )


hook = build_hook(
    Path(os.environ.get(CONFIG_ENV, "switchboard.yaml")),
    Path(os.environ.get(TRACE_ENV, "switchboard-trace.jsonl")),
)
