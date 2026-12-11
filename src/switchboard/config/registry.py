"""Resolve plug-in references to instances.

A reference is either an entry-point name registered in the group for that kind
(e.g. ``passthrough`` in ``switchboard.routers``) or a dotted path
(``pkg.module:Attr`` or ``pkg.module.Attr``). The resolved object is called with
no arguments to build the plug-in.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any

from switchboard.core.interfaces import Minimizer, Router, ToolSelector

ROUTER_GROUP = "switchboard.routers"
TOOL_SELECTOR_GROUP = "switchboard.tool_selectors"
MINIMIZER_GROUP = "switchboard.minimizers"


class PluginError(LookupError):
    pass


def resolve(ref: str, group: str) -> Any:
    """Return the object a reference points to (not instantiated)."""
    if ":" in ref or "." in ref:
        module_name, _, attr = ref.partition(":") if ":" in ref else ref.rpartition(".")
        try:
            return getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as e:
            raise PluginError(f"cannot import plug-in {ref!r}: {e}") from e
    matches = entry_points(group=group, name=ref)
    if not matches:
        raise PluginError(f"no plug-in named {ref!r} in entry-point group {group!r}")
    return next(iter(matches)).load()


def _build(ref: str, group: str, protocol: type, kind: str) -> Any:
    plugin = resolve(ref, group)()
    if not isinstance(plugin, protocol):
        raise PluginError(f"{ref!r} does not implement {kind}")
    return plugin


def load_router(ref: str) -> Router:
    plugin: Router = _build(ref, ROUTER_GROUP, Router, "Router")
    return plugin


def load_tool_selector(ref: str) -> ToolSelector:
    plugin: ToolSelector = _build(ref, TOOL_SELECTOR_GROUP, ToolSelector, "ToolSelector")
    return plugin


def load_minimizer(ref: str) -> Minimizer:
    plugin: Minimizer = _build(ref, MINIMIZER_GROUP, Minimizer, "Minimizer")
    return plugin
