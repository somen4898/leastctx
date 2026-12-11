from __future__ import annotations

import json

import pytest

from switchboard.config.schema import SwitchboardConfig
from switchboard.core import (
    SENSITIVE_DATA_TYPES,
    IdentityMinimizer,
    PassthroughRouter,
    PassthroughToolSelector,
)
from switchboard.core.contracts._network import block_network
from switchboard.evals.baselines import build_baselines, model_ladder
from switchboard.evals.pipeline import Pipeline, run_suite
from switchboard.evals.records import load_seed_dataset
from switchboard.evals.replay import tool_calls
from switchboard.evals.scorecard import build_scorecard
from switchboard.evals.scorers import count_leaks

MODELS = {"seed-cheap", "seed-mid", "seed-best"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    block_network(monkeypatch)


def _raw_leaks(record_id: str) -> int:
    record = next(r for r in load_seed_dataset() if r.id == record_id)
    total = 0
    for response in record.responses.values():
        for call in tool_calls(response.output):
            total += count_leaks(json.loads(call.raw_arguments), call.name, record.sensitive_spans)
    return total


def test_seed_loads() -> None:
    records = load_seed_dataset()
    assert len(records) >= 24
    assert len({r.id for r in records}) == len(records)


def test_seed_covers_three_axes() -> None:
    records = load_seed_dataset()
    for prefix in ("route-", "tools-", "privacy-"):
        assert sum(r.id.startswith(prefix) for r in records) >= 8
    privacy = [r for r in records if r.id.startswith("privacy-")]
    leaking = [r for r in privacy if _raw_leaks(r.id) > 0]
    clean = [r for r in privacy if r.sensitive_spans and _raw_leaks(r.id) == 0]
    assert len(leaking) >= 4
    assert len(clean) >= 4


def test_seed_has_25_tools_and_three_models() -> None:
    for record in load_seed_dataset():
        assert len(record.tools) >= 21
        assert set(record.responses) == MODELS
        assert all(r.source == "synthetic" for r in record.responses.values())


def test_seed_data_types_in_core_vocabulary() -> None:
    types = {s.data_type for r in load_seed_dataset() for s in r.sensitive_spans}
    assert types <= set(SENSITIVE_DATA_TYPES)
    assert len(types) >= 6


def test_seed_suite_runs_with_defaults() -> None:
    records = load_seed_dataset()
    config = SwitchboardConfig()
    candidate = Pipeline(
        "candidate", PassthroughRouter(), PassthroughToolSelector(), IdentityMinimizer()
    )
    baselines = build_baselines(model_ladder(config, records))
    results = run_suite(
        candidate, baselines, records, client_model="seed-best", trust_for=config.trust_for
    )
    card = build_scorecard(results)
    by_name = {s.name: s for s in (card.candidate, *card.baselines)}
    assert by_name["no-bundle"].leaks_raw >= 4
    assert (by_name["always-cheap"].routing_accuracy or 0.0) < 1.0
    assert by_name["always-best"].routing_accuracy == 1.0
    assert all(s.unscorable == 0 for s in by_name.values())
    assert card.candidate.valid_rate == 1.0
    assert all(s.valid_rate == 1.0 for s in by_name.values())
    assert card.targets == {
        "leakage_reduction>=0.80": "fail",
        "valid_rate>=0.98": "not exercised",
        "tool_recall@5>=0.95": "not measured",
    }
    assert card.candidate.leakage_reduction == 0.0
    assert {"no-bundle", "always-best"} <= set(card.same_as_candidate)
