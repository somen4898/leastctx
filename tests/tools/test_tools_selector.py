from __future__ import annotations

import pytest

from switchboard.config.registry import load_tool_selector
from switchboard.config.schema import SwitchboardConfig
from switchboard.core.contracts.tool_selector import ToolSelectorContract
from switchboard.core.interfaces import ToolSelector
from switchboard.core.types import Session, ToolDef, ToolPlan
from switchboard.tools.selector import (
    CALL_TOOL,
    SEARCH_TOOLS,
    FallbackToolSelector,
    ProviderToolSelector,
    stored_plan,
)


def _tools(n: int, prefix: str = "t") -> list[ToolDef]:
    return [
        {"name": f"{prefix}{i:02d}", "description": "d", "inputSchema": {"type": "object"}}
        for i in range(n)
    ]


def _names(tools: list[ToolDef]) -> tuple[str, ...]:
    return tuple(str(t["name"]) for t in tools)


def _session() -> Session:
    return Session("s1", last_active=0.0)


class TestProviderToolSelector(ToolSelectorContract):
    @pytest.fixture
    def selector(self) -> ToolSelector:
        return ProviderToolSelector()

    def test_twenty_tools_passthrough(self) -> None:
        tools = _tools(20)
        plan = ProviderToolSelector().plan(tools, "anthropic", _session())
        assert plan == ToolPlan("passthrough", _names(tools), ())

    @pytest.mark.parametrize("provider", ["anthropic", "openai"])
    def test_twenty_one_native_for_anthropic_and_openai(self, provider: str) -> None:
        tools = _tools(21)
        plan = ProviderToolSelector().plan(tools, provider, _session())
        assert plan == ToolPlan("native", (), _names(tools))

    def test_other_provider_passthrough_by_default(self) -> None:
        tools = _tools(21)
        plan = ProviderToolSelector().plan(tools, "other", _session())
        assert plan == ToolPlan("passthrough", _names(tools), ())

    def test_plan_reused_per_family(self) -> None:
        session = _session()
        first = ProviderToolSelector().plan(_tools(21), "anthropic", session)
        second = ProviderToolSelector().plan(_tools(3, "x"), "anthropic", session)
        assert second == first
        assert stored_plan(session, "anthropic") == first

    def test_separate_plan_per_family(self) -> None:
        session = _session()
        selector = ProviderToolSelector()
        tools = _tools(21)
        a = selector.plan(tools, "anthropic", session)
        o = selector.plan(tools, "other", session)
        assert a.mode == "native"
        assert o.mode == "passthrough"
        assert session.tool_plan == a
        assert stored_plan(session, "other") == o
        assert stored_plan(session, "openai") is None

    def test_loads_via_registry(self) -> None:
        config = SwitchboardConfig()
        assert isinstance(load_tool_selector("provider", config), ProviderToolSelector)
        assert isinstance(
            load_tool_selector("switchboard.tools.selector:FallbackToolSelector", config),
            FallbackToolSelector,
        )


class TestFallbackToolSelector(ToolSelectorContract):
    @pytest.fixture
    def selector(self) -> ToolSelector:
        return FallbackToolSelector()

    def test_fallback_selector_opt_in(self) -> None:
        tools = _tools(21)
        selector = FallbackToolSelector()
        plan = selector.plan(tools, "other", _session())
        assert plan == ToolPlan("fallback", (SEARCH_TOOLS, CALL_TOOL), _names(tools))
        assert selector.plan(tools, "anthropic", _session()).mode == "native"
        assert selector.plan(_tools(20), "other", _session()).mode == "passthrough"
