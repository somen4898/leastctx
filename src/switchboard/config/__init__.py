"""``switchboard.yaml`` schema, loader and plug-in registry."""

from switchboard.config.loader import load_config
from switchboard.config.registry import (
    PluginError,
    load_minimizer,
    load_router,
    load_tool_selector,
    resolve,
)
from switchboard.config.schema import (
    MinimizerConfig,
    PluginsConfig,
    RouterConfig,
    SwitchboardConfig,
    ToolConfig,
)

__all__ = [
    "MinimizerConfig",
    "PluginError",
    "PluginsConfig",
    "RouterConfig",
    "SwitchboardConfig",
    "ToolConfig",
    "load_config",
    "load_minimizer",
    "load_router",
    "load_tool_selector",
    "resolve",
]
