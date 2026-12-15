"""Build a FastMCP proxy that minimizes tool-call arguments."""

from __future__ import annotations

from typing import Any

from fastmcp.server import create_proxy
from fastmcp.server.providers.proxy import FastMCPProxy

from withheld.config import WithheldConfig
from withheld.core import Minimizer, TraceSink
from withheld.mcp_proxy.middleware import MinimizingMiddleware


def build_proxy(
    target: Any,
    *,
    server: str,
    minimizer: Minimizer,
    config: WithheldConfig,
    sink: TraceSink,
) -> FastMCPProxy:
    proxy = create_proxy(target, name=f"withheld:{server}")
    middleware = MinimizingMiddleware(
        minimizer,
        trust_for=lambda tool: config.trust_for(tool, server=server),
        sink=sink,
        server=server,
    )
    proxy.add_middleware(middleware)

    original = proxy.notify_tools_changed

    async def notify_tools_changed() -> None:
        middleware.clear_schemas()
        await original()

    proxy.notify_tools_changed = notify_tools_changed  # type: ignore[method-assign]
    return proxy
