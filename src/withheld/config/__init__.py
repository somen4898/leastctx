"""``withheld.yaml`` schema, loader and plug-in registry."""

from withheld.config.loader import load_config
from withheld.config.registry import (
    PluginError,
    load_minimizer,
    load_router,
    load_tool_selector,
    resolve,
)
from withheld.config.schema import (
    MinimizerConfig,
    PluginsConfig,
    RouterConfig,
    ToolConfig,
    WithheldConfig,
)

__all__ = [
    "MinimizerConfig",
    "PluginError",
    "PluginsConfig",
    "RouterConfig",
    "ToolConfig",
    "WithheldConfig",
    "load_config",
    "load_minimizer",
    "load_router",
    "load_tool_selector",
    "resolve",
]
