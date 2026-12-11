import sys
import types

import pytest

from switchboard.config import SwitchboardConfig, load_router
from switchboard.core import ChatRequest, ModelChoice, PassthroughRouter, Session


class ConfigRouter:
    def __init__(self, config: SwitchboardConfig) -> None:
        self.config = config

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        return ModelChoice(self.config.router.tiers["simple"], "simple", "cfg", False)


class PlainRouter:
    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        return ModelChoice("m", None, "plain", False)


@pytest.fixture(autouse=True)
def plugin_module(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("sb_fake_plugins")
    module.ConfigRouter = ConfigRouter  # type: ignore[attr-defined]
    module.PlainRouter = PlainRouter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sb_fake_plugins", module)


def test_factory_with_config_param_receives_config() -> None:
    cfg = SwitchboardConfig.model_validate({"router": {"tiers": {"simple": "cheap"}}})
    router = load_router("sb_fake_plugins:ConfigRouter", cfg)
    assert isinstance(router, ConfigRouter)
    assert router.config is cfg


def test_factory_with_config_param_gets_defaults_without_config() -> None:
    router = load_router("sb_fake_plugins:ConfigRouter")
    assert isinstance(router, ConfigRouter)
    assert router.config == SwitchboardConfig()


def test_factory_without_config_param_still_works() -> None:
    cfg = SwitchboardConfig()
    assert isinstance(load_router("sb_fake_plugins:PlainRouter", cfg), PlainRouter)
    assert isinstance(load_router("passthrough", cfg), PassthroughRouter)
