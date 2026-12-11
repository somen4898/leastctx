import json
from dataclasses import asdict

import fastmcp
import mcp_types as mt
import pytest
from fastmcp.exceptions import ToolError
from fastmcp.server import create_proxy
from mcp_proxy_fakes import (
    BlankingMinimizer,
    BlockingMinimizer,
    CrashingMinimizer,
    FakeState,
    ListSink,
    MinimizerContract,
    SchemaRecordingMinimizer,
    make_fake_server,
)

from switchboard.config import SwitchboardConfig, ToolConfig
from switchboard.core import Minimizer, value_hash
from switchboard.core.contracts._network import block_network
from switchboard.mcp_proxy.middleware import BLOCKED_STAGE, TOOL_CALL_STAGE, MinimizingMiddleware
from switchboard.mcp_proxy.server import build_proxy

pytestmark = pytest.mark.anyio

EMAIL_ARGS = {"text": "mail ana@example.com"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    block_network(monkeypatch)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _proxy(
    minimizer: Minimizer, config: SwitchboardConfig | None = None
) -> tuple[fastmcp.FastMCP, ListSink, FakeState]:
    fake, state = make_fake_server()
    sink = ListSink()
    proxy = build_proxy(
        fake,
        server="fake",
        minimizer=minimizer,
        config=config or SwitchboardConfig(),
        sink=sink,
    )
    return proxy, sink, state


class TestBlankingMinimizerContract(MinimizerContract):
    @pytest.fixture
    def minimizer(self) -> Minimizer:
        return BlankingMinimizer()


async def test_tool_list_passes_through() -> None:
    fake, _ = make_fake_server()
    proxy, _, _ = _proxy(BlankingMinimizer())
    async with fastmcp.Client(fake) as direct, fastmcp.Client(proxy) as c:
        tools = {t.name: t for t in await c.list_tools()}
        upstream = {t.name: t for t in await direct.list_tools()}
    assert set(tools) == {"echo", "fail", "nested", "ping", "picture", "mutate"}
    assert tools["echo"].input_schema == upstream["echo"].input_schema


async def test_identity_forwards_args() -> None:
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("echo", {"text": "hi", "n": 2})
    assert result.data == {"text": "hi", "n": 2}


async def test_nested_and_array_args() -> None:
    proxy, _, _ = _proxy(BlankingMinimizer())
    args = {"payload": {"a": {"b": [1, 2]}}, "items": ["x", "y"]}
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("nested", args)
    assert result.data == args


async def test_tool_without_parameters() -> None:
    rec = SchemaRecordingMinimizer()
    proxy, _, _ = _proxy(rec)
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("ping", {})
    assert result.data == "pong"
    assert not rec.schemas[0].get("required")
    assert rec.args == [{}]


async def test_non_text_result_passes_through() -> None:
    fake, _ = make_fake_server()
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(fake) as direct, fastmcp.Client(proxy) as c:
        expected = (await direct.call_tool("picture", {})).content[0]
        got = (await c.call_tool("picture", {})).content[0]
    assert isinstance(got, mt.ImageContent)
    assert isinstance(expected, mt.ImageContent)
    assert got.mime_type == "image/png"
    assert got.data == expected.data


async def test_error_result_passes_through() -> None:
    proxy, sink, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("fail", {"x": "y"}, raise_on_error=False)
    assert result.is_error
    assert isinstance(result.content[0], mt.TextContent)
    assert "upstream exploded" in result.content[0].text
    assert [e.payload["outcome"] for e in sink.events] == ["error"]


async def test_large_payload() -> None:
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("echo", {"text": "x" * 1_000_000})
    assert len(result.data["text"]) == 1_000_000


async def test_minimized_args_reach_upstream() -> None:
    proxy, _, _ = _proxy(BlankingMinimizer())
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("echo", EMAIL_ARGS)
    assert result.data["text"] == ""


async def test_trace_event_per_call() -> None:
    proxy, sink, _ = _proxy(BlankingMinimizer())
    async with fastmcp.Client(proxy) as c:
        await c.call_tool("echo", EMAIL_ARGS)
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.stage == TOOL_CALL_STAGE
    p = event.payload
    assert (p["server"], p["tool"], p["trust"], p["outcome"]) == (
        "fake",
        "echo",
        "third_party",
        "ok",
    )
    assert p["changes"][0]["value_hash"] == value_hash("mail ana@example.com", b"test-salt")
    assert "ana@example.com" not in json.dumps(asdict(event))


async def test_trust_uses_server_key() -> None:
    both = SwitchboardConfig(
        tools={"fake/echo": ToolConfig(trust="internal"), "echo": ToolConfig(trust="partner")}
    )
    only_bare = SwitchboardConfig(tools={"echo": ToolConfig(trust="partner")})
    trusts = []
    for config in (both, only_bare):
        proxy, sink, _ = _proxy(SchemaRecordingMinimizer(), config)
        async with fastmcp.Client(proxy) as c:
            await c.call_tool("echo", {"text": "hi"})
        trusts.append(sink.events[0].payload["trust"])
    assert trusts == ["internal", "partner"]


async def test_unknown_tool_error_passes_through() -> None:
    proxy, sink, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        with pytest.raises(ToolError, match="Unknown tool"):
            await c.call_tool("nope", {})
    assert sink.events == []


async def test_resources_pass_through() -> None:
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        contents = await c.read_resource("res://notes/today")
    first = contents[0]
    assert isinstance(first, mt.TextResourceContents)
    assert first.text == "remember the milk"


async def test_prompts_pass_through() -> None:
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        prompt = await c.get_prompt("greet", {"name": "Ana"})
    content = prompt.messages[0].content
    assert isinstance(content, mt.TextContent)
    assert content.text == "Hello Ana"


async def test_minimizer_blocked_returns_policy_error() -> None:
    proxy, sink, state = _proxy(BlockingMinimizer())
    async with fastmcp.Client(proxy) as c:
        with pytest.raises(ToolError, match="blocked by policy at /text") as exc:
            await c.call_tool("echo", EMAIL_ARGS)
    assert state.echo_calls == 0
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.stage == BLOCKED_STAGE
    assert event.payload["field_path"] == "/text"
    assert "ana@example.com" not in str(exc.value)
    assert "ana@example.com" not in json.dumps(asdict(event))


async def test_minimizer_crash_fails_closed() -> None:
    proxy, sink, state = _proxy(CrashingMinimizer())
    async with fastmcp.Client(proxy) as c:
        with pytest.raises(ToolError) as exc:
            await c.call_tool("echo", EMAIL_ARGS)
    assert str(exc.value) == "minimizer failed"
    assert state.echo_calls == 0
    event = sink.events[0]
    assert event.stage == BLOCKED_STAGE
    assert event.payload["error_type"] == "RuntimeError"
    assert "ana@example.com" not in json.dumps(asdict(event))


async def test_schema_cached_no_extra_upstream_requests() -> None:
    proxy, _, state = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        await c.list_tools()
        after_list = state.list_requests
        for _ in range(3):
            await c.call_tool("echo", {"text": "hi"})
    assert state.list_requests == after_list

    # fastmcp itself lists upstream while resolving the first call; the middleware
    # must add nothing on top of that, so compare against a bare proxy.
    bare_fake, bare_state = make_fake_server()
    async with fastmcp.Client(create_proxy(bare_fake)) as c:
        for _ in range(3):
            await c.call_tool("echo", {"text": "hi"})

    proxy, _, state = _proxy(SchemaRecordingMinimizer())
    async with fastmcp.Client(proxy) as c:
        for _ in range(3):
            await c.call_tool("echo", {"text": "hi"})
    assert state.list_requests == bare_state.list_requests


async def test_list_changed_clears_schema_cache() -> None:
    rec = SchemaRecordingMinimizer()
    proxy, _, _ = _proxy(rec)
    async with fastmcp.Client(proxy) as c:
        await c.call_tool("echo", {"text": "hi"})
        assert "tag" not in rec.schemas[-1]["properties"]
        await c.call_tool("mutate", {})
        await c.call_tool("echo", {"text": "hi"})
    assert "tag" in rec.schemas[-1]["properties"]


class _RaisingSink:
    def emit(self, event: object) -> None:
        raise OSError("disk full ana@example.com")


async def test_trace_write_failure_does_not_break_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake, _ = make_fake_server()
    proxy = build_proxy(
        fake,
        server="fake",
        minimizer=SchemaRecordingMinimizer(),
        config=SwitchboardConfig(),
        sink=_RaisingSink(),
    )
    async with fastmcp.Client(proxy) as c:
        result = await c.call_tool("echo", {"text": "hi"})
        assert result.data["text"] == "hi"
        with pytest.raises(ToolError, match="upstream exploded"):
            await c.call_tool("fail", {"x": "y"})
    err = capsys.readouterr().err
    assert "switchboard: trace write failed (OSError)" in err
    assert "ana@example.com" not in err


async def test_stale_listing_not_cached_after_clear() -> None:
    proxy, _, _ = _proxy(SchemaRecordingMinimizer())
    middleware = proxy.middleware[-1]
    assert isinstance(middleware, MinimizingMiddleware)
    tool = await proxy.get_tool("echo")
    assert tool is not None

    async def call_next(_ctx: object) -> list[object]:
        middleware.clear_schemas()
        return [tool]

    await middleware.on_list_tools(None, call_next)  # type: ignore[arg-type]
    assert middleware._schemas == {}


async def test_missing_request_context_fails_closed() -> None:
    proxy, sink, state = _proxy(SchemaRecordingMinimizer())
    middleware = proxy.middleware[-1]
    forwarded = False

    async def call_next(_ctx: object) -> None:
        nonlocal forwarded
        forwarded = True

    class _Ctx:
        fastmcp_context = None

    with pytest.raises(ToolError, match="no request context"):
        await middleware.on_call_tool(_Ctx(), call_next)  # type: ignore[arg-type]
    assert not forwarded
    assert sink.events == []
    assert state.echo_calls == 0
