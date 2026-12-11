"""Run every interface contract against the no-op defaults."""

from collections.abc import Mapping
from typing import Any

import pytest

from switchboard.core import (
    Change,
    IdentityMinimizer,
    Minimizer,
    MinimizerBlocked,
    PassthroughRouter,
    PassthroughToolSelector,
    Router,
    ToolDef,
    ToolSelector,
    Trust,
)
from switchboard.core.contracts import MinimizerContract, RouterContract, ToolSelectorContract


class TestPassthroughRouter(RouterContract):
    @pytest.fixture
    def router(self) -> Router:
        return PassthroughRouter()


class TestPassthroughToolSelector(ToolSelectorContract):
    @pytest.fixture
    def selector(self) -> ToolSelector:
        return PassthroughToolSelector()


class TestIdentityMinimizer(MinimizerContract):
    @pytest.fixture
    def minimizer(self) -> Minimizer:
        return IdentityMinimizer()


class BlockingMinimizer:
    """Refuses every call without echoing values: allowed by the contract."""

    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        raise MinimizerBlocked("/", f"{trust} tool not permitted")


class TestBlockingMinimizerIsAllowed(MinimizerContract):
    @pytest.fixture
    def minimizer(self) -> Minimizer:
        return BlockingMinimizer()
