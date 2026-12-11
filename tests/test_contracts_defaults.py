"""Run every interface contract against the no-op defaults."""

import pytest

from switchboard.core import (
    IdentityMinimizer,
    Minimizer,
    PassthroughRouter,
    PassthroughToolSelector,
    Router,
    ToolSelector,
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
