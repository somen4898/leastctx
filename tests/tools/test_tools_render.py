import copy
import json
from typing import Any

import pytest

from switchboard.core.types import ToolPlan
from switchboard.tools.convert import tool_name
from switchboard.tools.render import ANTHROPIC_SEARCH_TOOL, OPENAI_SEARCH_TOOL, render_tools


def _def(name: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": {"type": "object"}},
        **extra,
    }


DEFS = [_def("a", cache_control={"type": "ephemeral"}), _def("b"), _def("c")]


def test_passthrough_unchanged() -> None:
    plan = ToolPlan("passthrough", ("b", "a"), ())
    out = render_tools(plan, DEFS, "other")
    assert [tool_name(t) for t in out] == ["b", "a"]
    assert out[1] == DEFS[0]
    assert out[1] is not DEFS[0]


def test_native_anthropic_search_first_then_deferred() -> None:
    plan = ToolPlan("native", (), ("c", "a"))
    out = render_tools(plan, [*DEFS, _def("late")], "anthropic")
    assert out[0] == ANTHROPIC_SEARCH_TOOL
    assert ANTHROPIC_SEARCH_TOOL == {
        "type": "tool_search_tool_bm25_20251119",
        "name": "tool_search_tool_bm25",
    }
    assert [tool_name(t) for t in out[1:]] == ["c", "a", "b", "late"]
    assert all(t["defer_loading"] is True for t in out[1:])
    assert "defer_loading" not in out[0]


def test_native_openai_tool_search_first() -> None:
    out = render_tools(ToolPlan("native", (), ("a", "b", "c")), DEFS, "openai")
    assert out[0] == OPENAI_SEARCH_TOOL == {"type": "tool_search"}
    assert all(t["defer_loading"] is True for t in out[1:])


def test_native_strips_cache_control() -> None:
    nested = _def("n")
    nested["function"]["cache_control"] = {"type": "ephemeral"}
    out = render_tools(ToolPlan("native", (), ("a", "n")), [DEFS[0], nested], "anthropic")
    assert "cache_control" not in json.dumps(out)
    assert "cache_control" in DEFS[0]


def test_native_unknown_family_raises() -> None:
    with pytest.raises(ValueError):
        render_tools(ToolPlan("native", (), ("a",)), DEFS, "gemini")


def test_fallback_shows_only_synthetic() -> None:
    plan = ToolPlan("fallback", ("search_tools", "call_tool", "b"), ("a", "c"))
    out = render_tools(plan, DEFS, "other")
    assert [tool_name(t) for t in out] == ["b", "search_tools", "call_tool"]
    out = render_tools(ToolPlan("fallback", ("search_tools", "call_tool"), ("a",)), DEFS, "other")
    assert [tool_name(t) for t in out] == ["search_tools", "call_tool"]


def test_missing_names_skipped() -> None:
    out = render_tools(ToolPlan("passthrough", ("a", "zzz"), ()), DEFS, "other")
    assert [tool_name(t) for t in out] == ["a"]


def test_render_is_pure_and_identical() -> None:
    plans = [
        (ToolPlan("passthrough", ("a", "b"), ()), "other"),
        (ToolPlan("native", (), ("a", "b", "c")), "anthropic"),
        (ToolPlan("native", (), ("a", "b", "c")), "openai"),
        (ToolPlan("fallback", ("search_tools", "call_tool"), ("a",)), "other"),
    ]
    for plan, family in plans:
        defs = copy.deepcopy(DEFS)
        first = render_tools(plan, defs, family)
        assert defs == DEFS
        assert json.dumps(render_tools(plan, defs, family)) == json.dumps(first)

    plan = ToolPlan("native", (), ("a", "b", "c"))
    before = render_tools(plan, DEFS, "anthropic")
    after = render_tools(plan, [*DEFS, _def("new")], "anthropic")
    assert after[: len(before)] == before
    assert len(after) == len(before) + 1
    assert tool_name(after[-1]) == "new"


def test_fallback_render_isolated_from_constants() -> None:
    plan = ToolPlan("fallback", ("search_tools", "call_tool"), ())
    first = render_tools(plan, DEFS, "other")
    original = json.dumps(first)
    first[0]["function"]["parameters"]["properties"]["query"]["type"] = "mutated"
    first[1]["function"]["parameters"]["required"].append("x")
    assert json.dumps(render_tools(plan, DEFS, "other")) == original
