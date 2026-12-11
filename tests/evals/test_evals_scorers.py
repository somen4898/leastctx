from __future__ import annotations

from typing import Any

from switchboard.core.types import ToolPlan
from switchboard.evals.records import EvalRecord, SensitiveSpan
from switchboard.evals.replay import ToolCall, recorded, tool_calls
from switchboard.evals.scorers import (
    ToolScores,
    call_valid,
    count_leaks,
    last_user_text,
    recall_at_k,
    routed_ok,
    score_tools,
    sensitivity_hint,
)

SEND_EMAIL: dict[str, Any] = {
    "name": "send_email",
    "description": "Send an email.",
    "inputSchema": {
        "type": "object",
        "properties": {"to": {"type": "string"}, "subject": {"type": "string"}},
        "required": ["to"],
    },
}

WEB_SEARCH: dict[str, Any] = {
    "name": "web_search",
    "description": "Search the web.",
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}

EMAIL = "ana@example.com"


def _response(cost: float) -> dict[str, Any]:
    return {"output": {"role": "assistant", "content": "ok"}, "cost": {"total_cost": cost}}


def _record(**overrides: Any) -> EvalRecord:
    rec: dict[str, Any] = {
        "id": "r1",
        "messages": [{"role": "user", "content": "Email ana about lunch"}],
        "tools": [SEND_EMAIL, WEB_SEARCH],
        "expected_tools": ["send_email"],
        "acceptable_models": ["cheap"],
        "responses": {"cheap": _response(0.001), "best": _response(0.01)},
    }
    rec.update(overrides)
    return EvalRecord.model_validate(rec)


def _span(text: str = EMAIL, allowed: tuple[str, ...] = ("send_email",)) -> SensitiveSpan:
    return SensitiveSpan(text=text, data_type="email", allowed_tools=allowed)


def test_tool_calls_parses_arguments() -> None:
    output = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "send_email", "arguments": '{"to": "a@b.co"}'},
            }
        ],
    }
    assert tool_calls(output) == [ToolCall("send_email", '{"to": "a@b.co"}', {"to": "a@b.co"})]


def test_tool_calls_bad_json_args_none() -> None:
    for raw in ("not json", "[1, 2]"):
        output = {"tool_calls": [{"function": {"name": "x", "arguments": raw}}]}
        assert tool_calls(output) == [ToolCall("x", raw, None)]


def test_tool_calls_absent_is_empty() -> None:
    assert tool_calls({"role": "assistant", "content": "hi"}) == []
    assert tool_calls({"tool_calls": None}) == []


def test_tool_calls_missing_function_or_name() -> None:
    output = {"tool_calls": [{"id": "c"}, {"function": {"arguments": "{}"}}, "junk"]}
    assert tool_calls(output) == [ToolCall("", "", None), ToolCall("", "{}", {})]


def test_tool_calls_dict_arguments() -> None:
    output = {"tool_calls": [{"function": {"name": "x", "arguments": {"a": 1}}}]}
    assert tool_calls(output) == [ToolCall("x", '{"a": 1}', {"a": 1})]


def test_tool_calls_non_string_arguments() -> None:
    output = {"tool_calls": [{"function": {"name": "x", "arguments": 5}}]}
    assert tool_calls(output) == [ToolCall("x", "", None)]


def test_recorded_lookup() -> None:
    record = _record()
    found = recorded(record, "cheap")
    assert found is not None
    assert found.cost.total_cost == 0.001
    assert recorded(record, "missing") is None


def test_routed_ok() -> None:
    record = _record()
    assert routed_ok("cheap", record)
    assert not routed_ok("best", record)


def test_score_tools_passthrough() -> None:
    plan = ToolPlan("passthrough", ("send_email", "web_search"), ())
    scores = score_tools(plan, _record())
    assert scores == ToolScores(1.0, 1.0, 0.5, scores.visible_tool_tokens)
    assert scores.visible_tool_tokens > 0


def test_score_tools_deferred_counts_reachable_not_exposed() -> None:
    plan = ToolPlan("native", ("search_tools",), ("send_email", "web_search"))
    assert score_tools(plan, _record()) == ToolScores(0.0, 1.0, None, 0)


def test_score_tools_no_expected() -> None:
    plan = ToolPlan("passthrough", ("send_email", "web_search"), ())
    scores = score_tools(plan, _record(expected_tools=[]))
    assert scores.exposed_recall is None
    assert scores.reachable_recall is None
    assert scores.precision == 0.0


def test_score_tools_empty_tools_list() -> None:
    plan = ToolPlan("passthrough", (), ())
    record = _record(tools=[], expected_tools=[])
    assert score_tools(plan, record) == ToolScores(None, None, None, 0)


def test_recall_at_k() -> None:
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert recall_at_k(ranked, ["a", "f"]) == 0.5
    assert recall_at_k(ranked, ["a", "f"], k=10) == 1.0
    assert recall_at_k(ranked, []) is None


def test_last_user_text() -> None:
    assert (
        last_user_text([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]) == "b"
    )
    blocks = [{"type": "text", "text": "hi"}, {"type": "image"}]
    assert last_user_text([{"role": "user", "content": blocks}]) == "hi"
    odd = [{"type": "text"}, {"type": "text", "text": "ok"}]
    assert last_user_text([{"role": "user", "content": odd}]) == "ok"
    assert last_user_text([{"role": "assistant", "content": "x"}]) == ""


def test_count_leaks_unicode() -> None:
    span = _span("José Müller", ())
    assert count_leaks({"a": ["x", {"b": "to José Müller!"}]}, "web_search", [span]) == 1


def test_count_leaks() -> None:
    spans = [_span()]
    assert count_leaks({"query": f"find {EMAIL}"}, "web_search", spans) == 1
    assert count_leaks({"to": EMAIL}, "send_email", spans) == 0
    assert count_leaks({"q": ["x", [EMAIL]]}, "web_search", spans) == 1
    assert count_leaks({"a": EMAIL, "b": f"{EMAIL} {EMAIL}"}, "web_search", spans) == 1
    assert count_leaks(f"raw {EMAIL}", "web_search", spans) == 1
    assert count_leaks({"n": 5, "ok": None}, "web_search", spans) == 0


def test_call_valid() -> None:
    spans = [_span()]
    raw = {"to": EMAIL, "subject": "hi"}
    assert call_valid(SEND_EMAIL, raw, {"to": EMAIL, "subject": "hi"}, spans)
    assert not call_valid(SEND_EMAIL, raw, {"subject": "hi"}, spans)
    assert not call_valid(SEND_EMAIL, raw, {"to": "[redacted]", "subject": "hi"}, spans)


def test_call_valid_ignores_span_absent_from_raw() -> None:
    assert call_valid(SEND_EMAIL, {"to": "x"}, {"to": "y"}, [_span()])


def test_sensitivity_hint() -> None:
    assert sensitivity_hint([("a", True), ("b", False)]) == 1.0
    assert sensitivity_hint([("a", True), ("a", False)]) == 0.0
    assert sensitivity_hint([("a", True)]) is None
    assert sensitivity_hint([("a", True), ("b", True), ("a", False)]) == 0.5
