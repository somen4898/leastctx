"""The default plug-ins, loaded through the registry exactly as the CLI loads them, pass their
contract suites."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from switchboard.config import (
    PluginsConfig,
    SwitchboardConfig,
    load_minimizer,
    load_router,
    load_tool_selector,
)
from switchboard.core.contracts import MinimizerContract, RouterContract, ToolSelectorContract
from switchboard.core.interfaces import Minimizer, Router, ToolSelector

DEFAULTS = PluginsConfig()
CONFIG = SwitchboardConfig.model_validate(
    {"router": {"tiers": {"simple": "model-small", "reasoning": "model-large"}}}
)


class TestDefaultRouter(RouterContract):
    @pytest.fixture
    def router(self) -> Router:
        pytest.importorskip("litellm")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
            )
            return load_router(DEFAULTS.router, CONFIG)


class TestDefaultToolSelector(ToolSelectorContract):
    @pytest.fixture
    def selector(self) -> ToolSelector:
        return load_tool_selector(DEFAULTS.tool_selector, CONFIG)


class TestDefaultMinimizer(MinimizerContract):
    @pytest.fixture(autouse=True)
    def _salt_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path))

    @pytest.fixture
    def minimizer(self) -> Minimizer:
        return load_minimizer(DEFAULTS.minimizer, CONFIG)
