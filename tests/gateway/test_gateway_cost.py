"""Cost capture from LiteLLM's standard logging payload."""

from __future__ import annotations

from typing import Any

from switchboard.gateway.hook import cost_event


def _slo(**over: Any) -> dict[str, Any]:
    slo: dict[str, Any] = {
        "session_id": "s1",
        "model": "claude-haiku-4-5",
        "response_cost": 0.5,
        "cost_breakdown": {
            "input_cost": 0.1,
            "output_cost": 0.2,
            "cache_read_cost": 0.05,
            "cache_creation_cost": 0.15,
            "total_cost": 0.5,
        },
    }
    slo.update(over)
    return slo


def test_cost_event_reads_breakdown() -> None:
    event = cost_event(_slo())
    assert event is not None
    assert event.session_id == "s1"
    assert event.stage == "gateway.cost"
    assert dict(event.payload) == {
        "model": "claude-haiku-4-5",
        "response_cost": 0.5,
        "input_cost": 0.1,
        "output_cost": 0.2,
        "cache_read_cost": 0.05,
        "cache_creation_cost": 0.15,
    }


def test_missing_breakdown_zeroes() -> None:
    event = cost_event(_slo(cost_breakdown=None, response_cost=None))
    assert event is not None
    assert dict(event.payload) == {
        "model": "claude-haiku-4-5",
        "response_cost": 0.0,
        "input_cost": 0.0,
        "output_cost": 0.0,
        "cache_read_cost": 0.0,
        "cache_creation_cost": 0.0,
    }


def test_no_session_no_event() -> None:
    assert cost_event(_slo(session_id=None)) is None
    assert cost_event(_slo(session_id="")) is None
    assert cost_event({}) is None
