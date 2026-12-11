"""Router contract: only allowed models; respects pin; deterministic; no off-box calls."""

from __future__ import annotations

from typing import ClassVar

import pytest

from switchboard.core.contracts._network import block_network
from switchboard.core.interfaces import Router
from switchboard.core.types import ChatRequest, ModelChoice, Session

DEFAULT_MODELS = ("model-small", "model-large")


def _user_turn(model: str, text: str) -> ChatRequest:
    return ChatRequest("s1", {"model": model, "messages": [{"role": "user", "content": text}]})


def _mid_tool_chain(model: str) -> ChatRequest:
    return ChatRequest(
        "s1",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "What's the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "18C, cloudy"},
            ],
        },
    )


class RouterContract:
    allows_network: ClassVar[bool] = False
    """Set True for routers that are explicitly allowed to call out (paid, opt-in)."""

    @pytest.fixture
    def router(self) -> Router:
        raise NotImplementedError("override the `router` fixture")

    @pytest.fixture
    def allowed_models(self) -> frozenset[str]:
        """Models the router may return for ``requests``."""
        return frozenset(DEFAULT_MODELS)

    @pytest.fixture
    def requests(self, allowed_models: frozenset[str]) -> list[ChatRequest]:
        model = sorted(allowed_models)[0]
        return [
            _user_turn(model, "hi"),
            _user_turn(model, "Prove that there are infinitely many primes, step by step."),
            _mid_tool_chain(model),
        ]

    @pytest.fixture(autouse=True)
    def _no_network(self, monkeypatch: pytest.MonkeyPatch) -> None:
        if not self.allows_network:
            block_network(monkeypatch)

    def test_returns_only_allowed_models(
        self, router: Router, requests: list[ChatRequest], allowed_models: frozenset[str]
    ) -> None:
        for req in requests:
            choice = router.pick(req, Session(req.session_id, last_active=0.0))
            assert isinstance(choice, ModelChoice)
            assert choice.model in allowed_models

    def test_respects_pin_mid_tool_chain(
        self, router: Router, allowed_models: frozenset[str]
    ) -> None:
        models = sorted(allowed_models)
        pin = ModelChoice(model=models[-1], tier=None, reason="pinned earlier", pinned=True)
        req = _mid_tool_chain(models[0])
        session = Session(req.session_id, last_active=0.0, pin=pin)
        assert router.pick(req, session).model == pin.model

    def test_same_input_same_output(self, router: Router, requests: list[ChatRequest]) -> None:
        for req in requests:
            first = router.pick(req, Session(req.session_id, last_active=0.0))
            second = router.pick(req, Session(req.session_id, last_active=0.0))
            assert first == second
