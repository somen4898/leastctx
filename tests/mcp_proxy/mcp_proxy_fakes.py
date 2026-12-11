"""Fake upstream server and minimizers for the MCP proxy tests.

Also runnable as a stdio server: ``python mcp_proxy_fakes.py``.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import mcp_types as mt
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool
from fastmcp.utilities.types import Image

from switchboard.core import Change, MinimizerBlocked, ToolDef, TraceEvent, Trust, value_hash
from switchboard.core.contracts.minimizer import MinimizerContract

__all__ = ["MinimizerContract"]

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@dataclass
class FakeState:
    echo_calls: int = 0
    list_requests: int = 0


class _CountListRequests(Middleware):
    def __init__(self, state: FakeState) -> None:
        self._state = state

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        self._state.list_requests += 1
        return await call_next(context)


def make_fake_server() -> tuple[FastMCP, FakeState]:
    state = FakeState()
    server = FastMCP("fake")
    server.add_middleware(_CountListRequests(state))

    @server.tool
    def echo(text: str, n: int = 1) -> dict[str, Any]:
        state.echo_calls += 1
        return {"text": text, "n": n}

    @server.tool
    def fail(x: str) -> str:
        raise ToolError("upstream exploded")

    @server.tool
    def nested(payload: dict[str, Any], items: list[str]) -> dict[str, Any]:
        return {"payload": payload, "items": items}

    @server.tool
    def ping() -> str:
        return "pong"

    @server.tool
    def picture() -> Image:
        return Image(data=PNG_1X1, format="png")

    @server.tool
    async def mutate(ctx: Context) -> str:
        server.local_provider.remove_tool("echo")

        @server.tool(name="echo")
        def echo_with_tag(text: str, n: int = 1, tag: str = "") -> dict[str, Any]:
            state.echo_calls += 1
            return {"text": text, "n": n, "tag": tag}

        await ctx.send_notification(mt.ToolListChangedNotification())
        return "mutated"

    @server.resource("res://notes/today")
    def notes() -> str:
        return "remember the milk"

    @server.prompt
    def greet(name: str) -> str:
        return f"Hello {name}"

    return server, state


class BlankingMinimizer:
    """Blank every top-level string argument containing ``@``."""

    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        out: dict[str, Any] = {}
        changes: list[Change] = []
        for key, v in args.items():
            if isinstance(v, str) and "@" in v:
                out[key] = ""
                changes.append(
                    Change(f"/{key}", "email", "truncate", "test", value_hash(v, b"test-salt"))
                )
            else:
                out[key] = v
        return out, changes


class SchemaRecordingMinimizer:
    def __init__(self) -> None:
        self.schemas: list[dict[str, Any]] = []
        self.args: list[dict[str, Any]] = []

    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        self.schemas.append(tool_def["inputSchema"])
        self.args.append(dict(args))
        return dict(args), []


class BlockingMinimizer:
    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        raise MinimizerBlocked("/text", "email to third party")


class CrashingMinimizer:
    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        raise RuntimeError("secret ana@example.com")


@dataclass
class ListSink:
    events: list[TraceEvent] = field(default_factory=list)

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)


if __name__ == "__main__":
    make_fake_server()[0].run(show_banner=False)
