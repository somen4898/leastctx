from __future__ import annotations

import asyncio
import copy
import json
import warnings
from typing import Any

import pytest

with warnings.catch_warnings():
    # litellm declares TypedDicts with ReadOnly items; pydantic warns once per class.
    warnings.filterwarnings(
        "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
    )
    from switchboard.gateway.hook import SwitchboardHook

from switchboard.config.schema import SwitchboardConfig
from switchboard.core.hashing import value_hash
from switchboard.core.sessions import InMemorySessionStore
from switchboard.core.trace import TraceSink
from switchboard.core.types import TraceEvent
from switchboard.gateway.hook import reset_warnings
from switchboard.gateway.providers import search_family
from switchboard.gateway.session_id import session_id_for
from switchboard.router.classify import last_user_text
from switchboard.router.tiered import TieredRouter
from switchboard.tools.selector import ProviderToolSelector

HAIKU = "anthropic/claude-haiku-4-5"
GPT = "openai/gpt-5.4"
SALT = b"x" * 32
HEADERS = {"x-switchboard-session": "sess-1"}


class ListSink(TraceSink):
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)

    def of(self, stage: str) -> list[TraceEvent]:
        return [e for e in self.events if e.stage == stage]


def _sid(raw: str, caller: str = "anonymous") -> str:
    return "s-" + value_hash(f"{caller}\x00{raw}", SALT)[:32]


def _tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"does {name}",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _tools(count: int) -> list[dict[str, Any]]:
    return [_tool(f"tool_{i:02d}") for i in range(count)]


def _make(tiers: dict[str, str], stubs: dict[str, str]) -> tuple[SwitchboardHook, ListSink]:
    config = SwitchboardConfig.model_validate({"router": {"tiers": tiers}})
    sink = ListSink()
    router = TieredRouter(config, classify=lambda req: stubs[last_user_text(req)])  # type: ignore[arg-type,return-value]
    families = {model: search_family(model) for model in tiers.values()}
    hook = SwitchboardHook(
        router, ProviderToolSelector(config), InMemorySessionStore(), sink, families, salt=SALT
    )
    return hook, sink


def _user(text: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {"model": "ignored", "messages": [{"role": "user", "content": text}]}
    if tools is not None:
        data["tools"] = tools
    return data


def _tool_result(text: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    data = _user(text, tools)
    data["messages"] += [
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]
    return data


def _bytes(data: dict[str, Any]) -> str:
    return json.dumps(data["tools"], sort_keys=True)


@pytest.fixture
def simple_hook() -> tuple[SwitchboardHook, ListSink]:
    return _make({"simple": HAIKU}, {"hi": "simple", "again": "simple"})


def test_sets_model_and_session(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, _ = simple_hook
    out = hook.prepare(_user("hi"), HEADERS, "acompletion")
    assert out["model"] == HAIKU
    assert out["litellm_session_id"] == _sid("sess-1")
    assert hook.store.get(_sid("sess-1")).pin is not None


def test_pin_held_on_tool_result() -> None:
    hook, _ = _make({"simple": HAIKU, "complex": GPT}, {"hi": "simple"})
    hook.prepare(_user("hi"), HEADERS, "acompletion")
    out = hook.prepare(_tool_result("hi"), HEADERS, "acompletion")
    assert out["model"] == HAIKU


def test_visible_tools_byte_identical_three_turns(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, _ = simple_hook
    tools = _tools(25)
    first = hook.prepare(_user("hi", copy.deepcopy(tools)), HEADERS, "acompletion")
    second = hook.prepare(_tool_result("hi", copy.deepcopy(tools)), HEADERS, "acompletion")
    reordered = list(reversed(copy.deepcopy(tools)))
    reordered[0]["cache_control"] = {"type": "ephemeral"}
    third_in = _user("again", reordered)
    third_in["messages"] = first_messages = third_in["messages"]
    first_messages.insert(0, {"role": "user", "content": "hi"})
    third = hook.prepare(third_in, HEADERS, "acompletion")
    assert first["tools"][0]["type"] == "tool_search_tool_bm25_20251119"
    assert _bytes(first) == _bytes(second) == _bytes(third)


def test_unplanned_tool_keeps_visible_list(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, _ = simple_hook
    first = hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    before = _bytes(first)
    second = hook.prepare(
        _tool_result("hi", [*_tools(25), _tool("late_tool")]), HEADERS, "acompletion"
    )
    assert _bytes(second).startswith(before[:-1])
    assert first["tools"] == second["tools"][: len(first["tools"])]


def test_unplanned_tool_appended_in_native(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    late = [*_tools(25), _tool("late_tool")]
    second = hook.prepare(_tool_result("hi", late), HEADERS, "acompletion")
    assert second["tools"][-1]["function"]["name"] == "late_tool"
    assert second["tools"][-1]["defer_loading"] is True
    hook.prepare(_tool_result("hi", late), HEADERS, "acompletion")
    events = sink.of("gateway.tools.unplanned")
    assert [e.payload for e in events] == [
        {"family": "anthropic", "names": ["late_tool"], "appended": True}
    ]


def test_passthrough_forwards_clients_tool_list_each_turn(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, sink = simple_hook
    first = hook.prepare(_user("hi", _tools(5)), HEADERS, "acompletion")
    assert first["tools"] == _tools(5)
    turn2 = [*_tools(5)[1:], _tool("late_tool")]
    second = hook.prepare(_tool_result("hi", copy.deepcopy(turn2)), HEADERS, "acompletion")
    assert second["tools"] == turn2
    assert sink.of("gateway.tools.unplanned") == []
    third_tools = [*turn2, {"type": "custom", "name": "apply_patch"}]
    third = hook.prepare(_tool_result("hi", copy.deepcopy(third_tools)), HEADERS, "acompletion")
    assert third["tools"] == third_tools


def test_mixed_providers_one_plan_per_family() -> None:
    stubs = {"a": "simple", "b": "complex", "c": "simple"}
    hook, _ = _make({"simple": HAIKU, "complex": GPT}, stubs)
    tools = _tools(25)

    def turn(data: dict[str, Any]) -> dict[str, Any]:
        return hook.prepare(data, HEADERS, "acompletion")

    t1 = turn(_user("a", copy.deepcopy(tools)))
    t2 = turn(_tool_result("a", copy.deepcopy(tools)))
    t3 = turn(_user("b", copy.deepcopy(tools)))
    t4 = turn(_tool_result("b", list(reversed(copy.deepcopy(tools)))))
    t5 = turn(_user("c", copy.deepcopy(tools)))
    assert [t["model"] for t in (t1, t2, t3, t4, t5)] == [HAIKU, HAIKU, GPT, GPT, HAIKU]
    assert _bytes(t1) == _bytes(t2) == _bytes(t5)
    assert _bytes(t3) == _bytes(t4)
    assert t3["tools"][0] == {"type": "tool_search"}
    assert set(hook.store.get(_sid("sess-1")).extra["tool_plans"]) == {"anthropic", "openai"}


@pytest.mark.parametrize("tools", [None, []])
def test_no_tools_untouched(
    simple_hook: tuple[SwitchboardHook, ListSink], tools: list[Any] | None
) -> None:
    hook, sink = simple_hook
    data = _user("hi", tools)
    out = hook.prepare(data, HEADERS, "acompletion")
    assert out.get("tools") == tools
    assert ("tools" in out) == (tools is not None)
    assert sink.of("gateway.tools") == []
    assert hook.store.get(_sid("sess-1")).extra.get("tool_plans") is None


def test_messages_call_type_routes_only(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, sink = simple_hook
    tools = _tools(25)
    out = hook.prepare(_user("hi", copy.deepcopy(tools)), HEADERS, "anthropic_messages")
    assert out["model"] == HAIKU
    assert out["litellm_session_id"] == _sid("sess-1")
    assert out["tools"] == tools
    assert len(sink.of("gateway.route")) == 1
    assert sink.of("gateway.tools") == []


def test_trace_events_emitted(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    route = sink.of("gateway.route")[0]
    assert route.session_id == _sid("sess-1")
    assert route.payload == {"model": HAIKU, "tier": "simple", "reason": "tier simple"}
    assert sink.of("gateway.tools")[0].payload == {
        "family": "anthropic",
        "mode": "native",
        "visible_count": 1,
        "deferred_count": 25,
    }


def test_async_hook_reads_proxy_request_headers(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, _ = simple_hook
    data = _user("hi", _tools(3))
    data["proxy_server_request"] = {"headers": {"X-Switchboard-Session": "from-header"}}
    out = asyncio.run(hook.async_pre_call_hook(None, None, data, "acompletion"))
    assert out["litellm_session_id"] == _sid("from-header")
    assert out["model"] == HAIKU


@pytest.mark.parametrize("call_type", ["aresponses", "aembedding"])
def test_non_chat_call_types_untouched(
    simple_hook: tuple[SwitchboardHook, ListSink], call_type: str
) -> None:
    hook, sink = simple_hook
    data: dict[str, Any] = {"model": "client-model", "input": "hi"}
    before = copy.deepcopy(data)
    assert hook.prepare(data, HEADERS, call_type) == before
    assert hook.store.get(_sid("sess-1")).pin is None
    assert sink.events == []


def test_non_chat_call_type_without_model_no_keyerror() -> None:
    hook, _ = _make({"simple": HAIKU}, {})
    out = hook.prepare({"input": "hi"}, HEADERS, "aresponses")
    assert out == {"input": "hi"}


def test_non_function_tools_passthrough(simple_hook: tuple[SwitchboardHook, ListSink]) -> None:
    hook, sink = simple_hook
    tools = [*_tools(25), {"type": "custom", "name": "apply_patch"}]
    out = hook.prepare(_user("hi", copy.deepcopy(tools)), HEADERS, "acompletion")
    assert out["tools"] == tools
    assert [e.payload for e in sink.of("gateway.tools")] == [
        {"family": "anthropic", "mode": "passthrough", "skipped": "non_function_tools"}
    ]
    assert hook.store.get(_sid("sess-1")).extra.get("tool_plans") is None


def test_unplanned_reported_once_across_turns(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    late = [*_tools(25), _tool("late_tool")]
    for _ in range(3):
        hook.prepare(_tool_result("hi", copy.deepcopy(late)), HEADERS, "acompletion")
    assert len(sink.of("gateway.tools.unplanned")) == 1
    hook.prepare(_tool_result("hi", [*late, _tool("later")]), HEADERS, "acompletion")
    assert [e.payload["names"] for e in sink.of("gateway.tools.unplanned")] == [
        ["late_tool"],
        ["later"],
    ]


def test_non_function_tool_mid_session_keeps_stored_plan(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, sink = simple_hook
    first = hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    late = [*_tools(25), {"type": "custom", "name": "apply_patch"}]
    second = hook.prepare(_tool_result("hi", late), HEADERS, "acompletion")
    assert json.dumps(second["tools"]) == json.dumps(first["tools"])
    assert [e.payload for e in sink.of("gateway.tools.unplanned")] == [
        {"family": "anthropic", "names": ["apply_patch"], "appended": False}
    ]
    hook.prepare(_tool_result("hi", [*late, {"type": "web_search"}]), HEADERS, "acompletion")
    assert json.dumps(second["tools"]) == json.dumps(first["tools"])


def _prepare_as(
    hook: SwitchboardHook, caller: str, data: dict[str, Any], headers: Any = None
) -> Any:
    return hook.prepare(data, headers or {}, "acompletion", caller=caller)


def test_callers_with_identical_prompts_get_separate_sessions_and_pins() -> None:
    hook, _ = _make({"simple": HAIKU, "complex": GPT}, {"hi": "simple", "big": "complex"})
    a = _prepare_as(hook, "tok-a", _user("hi"))
    b = _prepare_as(hook, "tok-b", _user("hi"))
    assert a["litellm_session_id"] != b["litellm_session_id"]
    assert a["litellm_session_id"].startswith("s-")
    # caller A's session moves to a new tier; B's pin is unaffected
    a2 = _prepare_as(hook, "tok-a", _user("big"))
    assert a2["model"] == GPT
    b2 = _prepare_as(hook, "tok-b", _tool_result("hi"))
    assert b2["model"] == HAIKU
    assert hook.store.get(b["litellm_session_id"]).pin.model == HAIKU  # type: ignore[union-attr]


def test_caller_cannot_address_another_callers_session_header() -> None:
    hook, _ = _make({"simple": HAIKU}, {"hi": "simple"})
    a = _prepare_as(hook, "tok-a", _user("hi"), HEADERS)
    b = _prepare_as(hook, "tok-b", _user("hi"), HEADERS)
    assert a["litellm_session_id"] == _sid("sess-1", "tok-a")
    assert b["litellm_session_id"] == _sid("sess-1", "tok-b")
    assert a["litellm_session_id"] != b["litellm_session_id"]


def test_async_hook_uses_user_id_then_token_then_api_key() -> None:
    from types import SimpleNamespace

    hook, sink = _make({"simple": HAIKU}, {"hi": "simple"})

    def run(key: Any) -> str:
        out = asyncio.run(hook.async_pre_call_hook(key, None, _user("hi"), "acompletion"))
        return str(out["litellm_session_id"])

    both = SimpleNamespace(user_id="u1", token="t1", api_key="k1")
    assert run(both) == _sid(_derived(hook), "u1")
    assert run(SimpleNamespace(user_id="", token="t1", api_key="k1")) == _sid(_derived(hook), "t1")
    assert run(SimpleNamespace(user_id=None, token=None, api_key="k1")) == _sid(
        _derived(hook), "k1"
    )
    assert run(None) == _sid(_derived(hook), "anonymous")
    assert run(SimpleNamespace(user_id="u2", token="t1")) != run(both)
    assert {e.session_id for e in sink.of("gateway.route")} >= {run(both)}


def _derived(hook: SwitchboardHook) -> str:
    return session_id_for(_user("hi"), {}, hook.salt)


@pytest.fixture(autouse=True)
def _fresh_warning_flags() -> None:
    reset_warnings()


def test_hidden_tools_warning_trace_and_stderr_once(
    simple_hook: tuple[SwitchboardHook, ListSink], capsys: pytest.CaptureFixture[str]
) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    for extra in ("a", "b"):
        late = [*_tools(25), {"type": "custom", "name": f"late_{extra}"}]
        hook.prepare(_tool_result("hi", late), HEADERS, "acompletion")
    assert [e.payload for e in sink.of("gateway.warning")] == [
        {"kind": "unplanned_tools_hidden", "count": 1},
        {"kind": "unplanned_tools_hidden", "count": 1},
    ]
    err = capsys.readouterr().err
    assert err == (
        "switchboard gateway: warning: 1 tool(s) added mid-session stay hidden "
        "until a new session\n"
    )


def test_no_warning_when_tools_appended(
    simple_hook: tuple[SwitchboardHook, ListSink], capsys: pytest.CaptureFixture[str]
) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    hook.prepare(_tool_result("hi", [*_tools(25), _tool("late")]), HEADERS, "acompletion")
    assert sink.of("gateway.warning") == []
    assert capsys.readouterr().err == ""


def test_mixed_late_tools_report_not_appended(
    simple_hook: tuple[SwitchboardHook, ListSink],
) -> None:
    hook, sink = simple_hook
    hook.prepare(_user("hi", _tools(25)), HEADERS, "acompletion")
    late = [*_tools(25), _tool("late"), {"type": "custom", "name": "apply_patch"}]
    hook.prepare(_tool_result("hi", late), HEADERS, "acompletion")
    assert sink.of("gateway.tools.unplanned")[0].payload["appended"] is False
    assert sink.of("gateway.warning")[0].payload == {"kind": "unplanned_tools_hidden", "count": 1}
