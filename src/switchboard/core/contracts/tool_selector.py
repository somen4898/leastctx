"""ToolSelector contract: visible list identical every turn; every tool reachable."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from switchboard.core.interfaces import ToolSelector
from switchboard.core.types import Session, ToolDef, ToolPlan


def _tool(i: int) -> ToolDef:
    return {
        "name": f"tool_{i:02d}",
        "description": f"Sample tool number {i}.",
        "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }


class ToolSelectorContract:
    @pytest.fixture
    def selector(self) -> ToolSelector:
        raise NotImplementedError("override the `selector` fixture")

    @pytest.fixture(params=["anthropic", "openai", "other"])
    def provider(self, request: pytest.FixtureRequest) -> str:
        return str(request.param)

    @pytest.fixture(params=[0, 1, 20, 21, 60], ids=lambda n: f"{n}tools")
    def tools(self, request: pytest.FixtureRequest) -> Sequence[ToolDef]:
        return [_tool(i) for i in range(int(request.param))]

    def test_returns_plan(
        self, selector: ToolSelector, tools: Sequence[ToolDef], provider: str
    ) -> None:
        plan = selector.plan(tools, provider, Session("s1", last_active=0.0))
        assert isinstance(plan, ToolPlan)
        assert plan.mode in ("native", "fallback", "passthrough")

    def test_visible_list_identical_every_turn(
        self, selector: ToolSelector, tools: Sequence[ToolDef], provider: str
    ) -> None:
        session = Session("s1", last_active=0.0)
        plans = [selector.plan(tools, provider, session) for _ in range(3)]
        assert all(p == plans[0] for p in plans)

    def test_every_tool_reachable(
        self, selector: ToolSelector, tools: Sequence[ToolDef], provider: str
    ) -> None:
        plan = selector.plan(tools, provider, Session("s1", last_active=0.0))
        reachable = set(plan.always_loaded) | set(plan.deferred)
        assert {t["name"] for t in tools} <= reachable

    def test_passthrough_hides_nothing(
        self, selector: ToolSelector, tools: Sequence[ToolDef], provider: str
    ) -> None:
        plan = selector.plan(tools, provider, Session("s1", last_active=0.0))
        if plan.mode == "passthrough":
            assert plan.deferred == ()
            assert [t["name"] for t in tools] == list(plan.always_loaded)
