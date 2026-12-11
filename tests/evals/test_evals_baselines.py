from __future__ import annotations

from typing import Any

import pytest

from switchboard.config.schema import SwitchboardConfig
from switchboard.core import ChatRequest, Router, Session
from switchboard.core.contracts import RouterContract
from switchboard.evals.baselines import (
    FixedRouter,
    SeededRandomRouter,
    build_baselines,
    model_ladder,
)
from switchboard.evals.records import EvalRecord


class TestFixedRouter(RouterContract):
    @pytest.fixture
    def router(self) -> Router:
        return FixedRouter("model-small")


class TestSeededRandomRouter(RouterContract):
    @pytest.fixture
    def router(self) -> Router:
        return SeededRandomRouter(["model-small", "model-large"])


def _req(session_id: str, text: str) -> ChatRequest:
    return ChatRequest(session_id, {"model": "x", "messages": [{"role": "user", "content": text}]})


def _record(responses: dict[str, float]) -> EvalRecord:
    data: dict[str, Any] = {
        "id": "r",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "expected_tools": [],
        "acceptable_models": [],
        "responses": {
            m: {"output": {"role": "assistant", "content": "ok"}, "cost": {"total_cost": c}}
            for m, c in responses.items()
        },
    }
    return EvalRecord.model_validate(data)


def test_random_router_is_content_blind() -> None:
    router = SeededRandomRouter(["a", "b", "c"], seed=3)
    one = router.pick(_req("s", "hello"), Session("s", last_active=0.0))
    two = router.pick(_req("s", "something else entirely"), Session("s", last_active=0.0))
    assert one == two
    assert one.reason == "random-tier"


def test_random_router_spreads() -> None:
    router = SeededRandomRouter(["a", "b"])
    picks = [
        router.pick(_req(f"s{i}", "x"), Session(f"s{i}", last_active=0.0)).model for i in range(200)
    ]
    assert picks.count("a") >= 60
    assert picks.count("b") >= 60


def test_random_router_rejects_empty() -> None:
    with pytest.raises(ValueError):
        SeededRandomRouter([])


def test_fixed_router_choice() -> None:
    choice = FixedRouter("m").pick(_req("s", "x"), Session("s", last_active=0.0))
    assert (choice.model, choice.tier, choice.reason, choice.pinned) == (
        "m",
        None,
        "fixed:m",
        False,
    )


def test_model_ladder_from_tiers() -> None:
    config = SwitchboardConfig.model_validate(
        {"router": {"tiers": {"reasoning": "b", "simple": "a", "medium": "a"}}}
    )
    assert model_ladder(config, []) == ["a", "b"]


def test_model_ladder_orders_all_tiers() -> None:
    config = SwitchboardConfig.model_validate(
        {"router": {"tiers": {"reasoning": "d", "complex": "c", "medium": "b", "simple": "a"}}}
    )
    assert model_ladder(config, []) == ["a", "b", "c", "d"]


def test_model_ladder_by_cost_when_no_tiers() -> None:
    records = [_record({"best": 0.02, "cheap": 0.001}), _record({"best": 0.04, "cheap": 0.003})]
    assert model_ladder(SwitchboardConfig(), records) == ["cheap", "best"]


def test_model_ladder_cost_ties_break_by_name() -> None:
    assert model_ladder(SwitchboardConfig(), [_record({"b": 0.1, "a": 0.1})]) == ["a", "b"]


def test_build_baselines_names() -> None:
    pipelines = build_baselines(["cheap", "best"])
    assert [p.name for p in pipelines] == [
        "no-bundle",
        "always-cheap",
        "always-best",
        "random-tier",
    ]
    req = _req("s", "x")
    session = Session("s", last_active=0.0)
    assert [p.router.pick(req, session).model for p in pipelines[:3]] == ["x", "cheap", "best"]


def test_build_baselines_rejects_empty_ladder() -> None:
    with pytest.raises(ValueError):
        build_baselines([])


def test_model_ladder_excludes_record_missing_a_model() -> None:
    covering = _record({"a": 0.01, "b": 0.02, "c": 0.03})
    partial = _record({"a": 9.0, "b": 0.0})
    assert model_ladder(SwitchboardConfig(), [covering, partial]) == ["a", "b", "c"]


def test_model_ladder_without_covering_record_raises() -> None:
    records = [_record({"a": 0.1, "b": 0.2}), _record({"b": 0.1, "c": 0.2})]
    with pytest.raises(ValueError, match="no record has responses for every model"):
        model_ladder(SwitchboardConfig(), records)
