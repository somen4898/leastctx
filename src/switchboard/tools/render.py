import copy
from collections.abc import Mapping, Sequence
from typing import Any

from switchboard.core.types import ToolPlan
from switchboard.tools.convert import tool_name, tooldef_to_openai
from switchboard.tools.fallback import CALL_TOOL_DEF, SEARCH_TOOLS_DEF
from switchboard.tools.selector import CALL_TOOL, NATIVE_PROVIDERS, SEARCH_TOOLS

ANTHROPIC_SEARCH_TOOL: dict[str, Any] = {
    "type": "tool_search_tool_bm25_20251119",
    "name": "tool_search_tool_bm25",
}
OPENAI_SEARCH_TOOL: dict[str, Any] = {"type": "tool_search"}

_SEARCH_TOOLS_BY_FAMILY = {"anthropic": ANTHROPIC_SEARCH_TOOL, "openai": OPENAI_SEARCH_TOOL}
_SYNTHETIC = frozenset({SEARCH_TOOLS, CALL_TOOL})


def render_tools(
    plan: ToolPlan, defs: Sequence[Mapping[str, Any]], family: str
) -> list[dict[str, Any]]:
    """Render the tool list the model sees. Pure: same inputs, same output."""
    by_name = {tool_name(d): d for d in defs}

    if plan.mode == "passthrough":
        return [copy.deepcopy(dict(by_name[n])) for n in plan.always_loaded if n in by_name]

    if plan.mode == "native":
        if family not in NATIVE_PROVIDERS:
            raise ValueError(f"No native tool search for provider family {family!r}")
        planned = set(plan.deferred)
        names = [n for n in plan.deferred if n in by_name]
        names += [n for n in by_name if n not in planned]
        return [
            copy.deepcopy(_SEARCH_TOOLS_BY_FAMILY[family]),
            *(_deferred(by_name[n]) for n in names),
        ]

    real = [
        copy.deepcopy(dict(by_name[n]))
        for n in plan.always_loaded
        if n in by_name and n not in _SYNTHETIC
    ]
    return [
        *real,
        copy.deepcopy(tooldef_to_openai(SEARCH_TOOLS_DEF)),
        copy.deepcopy(tooldef_to_openai(CALL_TOOL_DEF)),
    ]


def _deferred(tool: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(tool))
    out.pop("cache_control", None)
    function = out.get("function")
    if isinstance(function, dict):
        function.pop("cache_control", None)
    out["defer_loading"] = True
    return out
