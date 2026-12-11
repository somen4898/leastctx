"""FastMCP middleware that minimizes tool-call arguments before they reach upstream."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import mcp_types as mt
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult

from switchboard.core import Minimizer, MinimizerBlocked, ToolDef, TraceEvent, TraceSink, Trust

TOOL_CALL_STAGE = "mcp_proxy.tool_call"
BLOCKED_STAGE = "mcp_proxy.blocked"
_DEFAULT_SESSION = "mcp-proxy"


def _tool_def(tool: Tool) -> ToolDef:
    return {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.parameters,
    }


class MinimizingMiddleware(Middleware):
    def __init__(
        self,
        minimizer: Minimizer,
        trust_for: Callable[[str], Trust],
        sink: TraceSink,
        server: str,
    ) -> None:
        self._minimizer = minimizer
        self._trust_for = trust_for
        self._sink = sink
        self._server = server
        self._schemas: dict[str, ToolDef] = {}
        self._generation = 0

    def clear_schemas(self) -> None:
        self._generation += 1
        self._schemas.clear()

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        generation = self._generation
        tools = await call_next(context)
        if generation == self._generation:
            self._schemas = {t.name: _tool_def(t) for t in tools}
        return tools

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        ctx = context.fastmcp_context
        if ctx is None:
            raise ToolError("switchboard: no request context")
        name = context.message.name
        tool_def = self._schemas.get(name)
        if tool_def is None:
            # A fresh upstream listing: the proxy's own tool lookup serves a cached
            # listing that is not invalidated by tools/list_changed.
            generation = self._generation
            tools = await ctx.fastmcp.list_tools(run_middleware=False)
            fresh = {t.name: _tool_def(t) for t in tools}
            if generation == self._generation:
                self._schemas = fresh
            tool_def = fresh.get(name)
            if tool_def is None:
                raise ToolError(f"Unknown tool: {name!r}")

        try:
            session_id = ctx.session_id
        except RuntimeError:
            session_id = _DEFAULT_SESSION
        trust = self._trust_for(name)
        base: dict[str, Any] = {"server": self._server, "tool": name, "trust": trust}

        started = time.perf_counter()
        try:
            new_args, changes = self._minimizer.minimize(
                tool_def, context.message.arguments or {}, trust
            )
        except MinimizerBlocked as e:
            self._emit(
                session_id,
                BLOCKED_STAGE,
                base | {"field_path": e.field_path, "error_type": "MinimizerBlocked"},
            )
            raise ToolError(f"blocked by policy at {e.field_path}") from None
        except Exception as e:
            self._emit(
                session_id,
                BLOCKED_STAGE,
                base | {"field_path": None, "error_type": type(e).__name__},
            )
            raise ToolError("minimizer failed") from None
        minimize_ms = (time.perf_counter() - started) * 1000

        forwarded = context.copy(message=context.message.model_copy(update={"arguments": new_args}))
        outcome = "error"
        try:
            result = await call_next(forwarded)
            outcome = "error" if result.is_error else "ok"
            return result
        finally:
            self._emit(
                session_id,
                TOOL_CALL_STAGE,
                base
                | {
                    "minimizer": type(self._minimizer).__name__,
                    "changes": [asdict(c) for c in changes],
                    "minimize_ms": minimize_ms,
                    "outcome": outcome,
                },
            )

    def _emit(self, session_id: str, stage: str, payload: dict[str, Any]) -> None:
        try:
            self._sink.emit(TraceEvent.now(session_id, stage, payload))
        except Exception as e:
            print(f"switchboard: trace write failed ({type(e).__name__})", file=sys.stderr)
