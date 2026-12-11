"""Resolve plug-in references to instances.

A reference is either an entry-point name registered in the group for that kind
(e.g. ``passthrough`` in ``leastctx.routers``) or a dotted path
(``pkg.module:Attr`` or ``pkg.module.Attr``). The resolved object is a factory
(usually a class). If its signature has a ``config`` parameter it is called with
the loaded ``LeastctxConfig`` as ``config=``; otherwise with no arguments.
"""

from __future__ import annotations

import importlib
import inspect
from importlib.metadata import entry_points
from typing import Any

from leastctx.config.schema import LeastctxConfig
from leastctx.core.interfaces import Minimizer, Router, ToolSelector

ROUTER_GROUP = "leastctx.routers"
TOOL_SELECTOR_GROUP = "leastctx.tool_selectors"
MINIMIZER_GROUP = "leastctx.minimizers"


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
    try:
        return next(iter(matches)).load()
    except (ImportError, AttributeError) as e:
        raise PluginError(f"cannot load plug-in {ref!r} from {group!r}: {e}") from e


def _accepts_config(factory: Any) -> bool:
    try:
        return "config" in inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return False


def _build(ref: str, group: str, protocol: type, kind: str, config: LeastctxConfig | None) -> Any:
    factory = resolve(ref, group)
    if _accepts_config(factory):
        plugin = factory(config=config if config is not None else LeastctxConfig())
    else:
        plugin = factory()
    if not isinstance(plugin, protocol):
        raise PluginError(f"{ref!r} does not implement {kind}")
    return plugin


def load_router(ref: str, config: LeastctxConfig | None = None) -> Router:
    plugin: Router = _build(ref, ROUTER_GROUP, Router, "Router", config)
    return plugin


def load_tool_selector(ref: str, config: LeastctxConfig | None = None) -> ToolSelector:
    plugin: ToolSelector = _build(ref, TOOL_SELECTOR_GROUP, ToolSelector, "ToolSelector", config)
    return plugin


def load_minimizer(ref: str, config: LeastctxConfig | None = None) -> Minimizer:
    plugin: Minimizer = _build(ref, MINIMIZER_GROUP, Minimizer, "Minimizer", config)
    return plugin
