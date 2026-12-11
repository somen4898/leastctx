"""``leastctx.yaml`` schema, loader and plug-in registry."""

from leastctx.config.loader import load_config
from leastctx.config.registry import (
    PluginError,
    load_minimizer,
    load_router,
    load_tool_selector,
    resolve,
)
from leastctx.config.schema import (
    LeastctxConfig,
    MinimizerConfig,
    PluginsConfig,
    RouterConfig,
    ToolConfig,
)

__all__ = [
    "LeastctxConfig",
    "MinimizerConfig",
    "PluginError",
    "PluginsConfig",
    "RouterConfig",
    "ToolConfig",
    "load_config",
    "load_minimizer",
    "load_router",
    "load_tool_selector",
    "resolve",
]
