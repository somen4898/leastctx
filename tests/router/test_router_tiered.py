from __future__ import annotations

import warnings

import pytest

pytest.importorskip("litellm")

from switchboard.config.registry import load_router
from switchboard.config.schema import SwitchboardConfig
from switchboard.core.contracts.router import RouterContract
from switchboard.core.interfaces import Router
from switchboard.core.types import ChatRequest, ModelChoice, Session, Tier
from switchboard.router.classify import (
    Classifier,
    last_user_text,
    litellm_heuristic_classifier,
    system_text,
)
from switchboard.router.tiered import TieredRouter

FULL_TIERS = {
    "simple": "model-small",
    "medium": "model-small",
    "complex": "model-large",
    "reasoning": "model-large",
}
FOUR_MODELS = {"simple": "m-s", "medium": "m-m", "complex": "m-c", "reasoning": "m-r"}


def _config(tiers: dict[str, str]) -> SwitchboardConfig:
    return SwitchboardConfig.model_validate({"router": {"tiers": tiers}})


def _stub(mapping: dict[str, Tier]) -> Classifier:
    return lambda request: mapping[last_user_text(request)]


def _user(text: str) -> ChatRequest:
    return ChatRequest("s", {"messages": [{"role": "user", "content": text}]})


def _pin(model: str, tier: Tier | None) -> ModelChoice:
    return ModelChoice(model, tier, "earlier", True)


def _session(pin: ModelChoice | None = None) -> Session:
    return Session("s", last_active=0.0, pin=pin)


class TestTieredRouter(RouterContract):
    @pytest.fixture
    def router(self) -> Router:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
            )
            router = TieredRouter(_config(FULL_TIERS))
            router.pick(_user("warm up"), _session())
        return router


def test_new_session_gets_tier_reason() -> None:
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "complex"}))
    choice = router.pick(_user("q"), _session())
    assert choice == ModelChoice("m-c", "complex", "tier complex", True)


def test_pin_kept_on_tool_result_turn() -> None:
    pin = _pin("m-s", "simple")
    request = ChatRequest(
        "s",
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "user", "content": [{"type": "tool_result", "content": "x"}]},
            ]
        },
    )
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "reasoning"}))
    assert router.pick(request, _session(pin)) is pin


def test_switch_up_one_tier_when_model_differs() -> None:
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "medium"}))
    choice = router.pick(_user("q"), _session(_pin("m-s", "simple")))
    assert choice == ModelChoice("m-m", "medium", "switch simple->medium", True)


def test_no_switch_up_when_same_model() -> None:
    pin = _pin("model-small", "simple")
    router = TieredRouter(_config(FULL_TIERS), classify=_stub({"q": "medium"}))
    assert router.pick(_user("q"), _session(pin)) is pin


def test_no_switch_down_one_tier() -> None:
    pin = _pin("m-c", "complex")
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "medium"}))
    assert router.pick(_user("q"), _session(pin)) is pin


def test_switch_down_two_tiers() -> None:
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "simple"}))
    choice = router.pick(_user("q"), _session(_pin("m-c", "complex")))
    assert choice == ModelChoice("m-s", "simple", "switch complex->simple", True)


def test_no_down_switch_to_same_model() -> None:
    pin = _pin("model-x", "reasoning")
    router = TieredRouter(
        _config({"simple": "model-x", "reasoning": "model-x"}), classify=_stub({"q": "simple"})
    )
    assert router.pick(_user("q"), _session(pin)) is pin


def test_pin_without_tier_is_kept() -> None:
    pin = _pin("other", None)
    router = TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "reasoning"}))
    assert router.pick(_user("q"), _session(pin)) is pin


def test_missing_tier_uses_nearest() -> None:
    router = TieredRouter(
        _config({"medium": "m-m", "reasoning": "m-r"}),
        classify=_stub({"a": "simple", "b": "complex"}),
    )
    assert router.pick(_user("a"), _session()) == ModelChoice("m-m", "medium", "tier medium", True)
    assert router.pick(_user("b"), _session()) == ModelChoice(
        "m-r", "reasoning", "tier reasoning", True
    )


def test_does_not_mutate_session() -> None:
    session = _session()
    TieredRouter(_config(FOUR_MODELS), classify=_stub({"q": "simple"})).pick(_user("q"), session)
    assert session.pin is None


def test_empty_tiers_raises() -> None:
    with pytest.raises(ValueError, match=r"router\.tiers is empty"):
        TieredRouter(SwitchboardConfig())


def test_loads_via_registry_with_config() -> None:
    router = load_router("tiered", _config(FULL_TIERS))
    assert isinstance(router, TieredRouter)


def test_classifier_built_lazily_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def factory() -> Classifier:
        calls.append(1)
        return lambda request: "simple"

    monkeypatch.setattr("switchboard.router.tiered.litellm_heuristic_classifier", factory)
    router = TieredRouter(_config(FOUR_MODELS))
    assert calls == []
    router.pick(_user("a"), _session())
    router.pick(_user("b"), _session())
    assert calls == [1]


def test_last_user_text_handles_parts() -> None:
    request = ChatRequest(
        "s",
        {
            "messages": [
                {"role": "user", "content": "old"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "line one"},
                        {"type": "image_url", "image_url": {"url": "u"}},
                        {"type": "text", "text": "line two"},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "content": "x"}]},
                {"role": "tool", "content": "t"},
            ]
        },
    )
    assert last_user_text(request) == "line one\nline two"
    assert last_user_text(ChatRequest("s", {"messages": []})) == ""


def test_system_text() -> None:
    request = ChatRequest(
        "s",
        {
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "system", "content": [{"type": "text", "text": "be kind"}]},
                {"role": "user", "content": "hi"},
            ]
        },
    )
    assert system_text(request) == "be brief\nbe kind"
    assert system_text(_user("hi")) is None


def test_heuristic_classifier_returns_tier() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
        )
        classify = litellm_heuristic_classifier()
    assert classify(_user("hi")) in FULL_TIERS


def test_system_text_includes_top_level_system() -> None:
    string = ChatRequest("s", {"system": "top", "messages": [{"role": "user", "content": "hi"}]})
    assert system_text(string) == "top"
    blocks = ChatRequest(
        "s",
        {
            "system": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
            "messages": [{"role": "system", "content": "msg"}, {"role": "user", "content": "hi"}],
        },
    )
    assert system_text(blocks) == "one\ntwo\nmsg"


def _counting_stub(tier: Tier) -> tuple[Classifier, list[int]]:
    calls: list[int] = []

    def classify(request: ChatRequest) -> Tier:
        calls.append(1)
        return tier

    return classify, calls


def test_tool_result_with_text_blocks_keeps_pin_without_classifying() -> None:
    pin = _pin("m-s", "simple")
    request = ChatRequest(
        "s",
        {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "content": "x"},
                        {"type": "text", "text": "<system-reminder>be careful</system-reminder>"},
                    ],
                },
            ]
        },
    )
    classify, calls = _counting_stub("reasoning")
    router = TieredRouter(_config(FOUR_MODELS), classify=classify)
    assert router.pick(request, _session(pin)) is pin
    assert calls == []


def test_tool_role_last_message_keeps_pin_without_classifying() -> None:
    pin = _pin("m-s", "simple")
    request = ChatRequest(
        "s",
        {"messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "t"}]},
    )
    classify, calls = _counting_stub("reasoning")
    router = TieredRouter(_config(FOUR_MODELS), classify=classify)
    assert router.pick(request, _session(pin)) is pin
    assert calls == []
