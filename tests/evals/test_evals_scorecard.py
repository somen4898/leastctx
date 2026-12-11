import json

import pytest

from switchboard.evals.pipeline import RecordResult
from switchboard.evals.records import Cost
from switchboard.evals.scorecard import build_scorecard, summarize, to_json, to_markdown
from switchboard.evals.scorers import ToolScores

NOTE = (
    "Dollar columns are the replayed cost of the chosen model only (routing). "
    "Tool-selection savings are not priced; compare visible tool-def tokens instead."
)


def _result(
    *,
    ok: bool | None = True,
    cost: float | None = 1.0,
    synthetic: bool = False,
    model: str = "m",
    sensitive: bool = False,
    calls: int = 1,
    valid: int = 1,
    leaks_raw: int = 0,
    leaks: int = 0,
    recall5: float | None = 1.0,
    exposed: float | None = 1.0,
) -> RecordResult:
    return RecordResult(
        record_id="r",
        model=model,
        sensitive=sensitive,
        routed_ok=ok,
        tools=ToolScores(exposed, exposed, 0.5, 100),
        recall_at_5=recall5,
        cost=None if cost is None else Cost(total_cost=cost, cache_read_cost=0.25),
        synthetic=synthetic,
        calls=calls,
        valid_calls=valid,
        blocked=0,
        leaks_raw=leaks_raw,
        leaks=leaks,
        overhead_ms=2.0,
    )


def _suite(
    candidate: list[RecordResult], no_bundle: list[RecordResult] | None = None
) -> dict[str, list[RecordResult]]:
    base = no_bundle if no_bundle is not None else [_result(leaks_raw=10, leaks=10)]
    return {
        "candidate": candidate,
        "no-bundle": base,
        "always-cheap": [_result()],
        "always-best": [_result()],
        "random-tier": [_result()],
    }


def test_summarize_rates_and_costs() -> None:
    s = summarize(
        "x",
        [_result(), _result(ok=False), _result(ok=None, cost=None, recall5=None, exposed=None)],
    )
    assert s.records == 3
    assert s.unscorable == 1
    assert s.routing_accuracy == 0.5
    assert s.total_cost == 2.0
    assert s.cost_per_task == 1.0
    assert s.cache_read_cost == 0.5
    assert s.exposed_recall == 1.0
    assert s.valid_rate == 1.0
    assert s.models == {"m": 3}


def test_leakage_reduction_and_targets() -> None:
    card = build_scorecard(_suite([_result(leaks_raw=10, leaks=1)]))
    assert card.leakage_reduction == pytest.approx(0.9)
    assert card.targets == {
        "leakage_reduction>=0.80": True,
        "valid_rate>=0.98": True,
        "tool_recall@5>=0.95": True,
    }


def test_zero_baseline_leaks_gives_na() -> None:
    card = build_scorecard(_suite([_result()], [_result()]))
    assert card.leakage_reduction is None
    assert card.targets["leakage_reduction>=0.80"] is None
    assert "n/a" in to_markdown(card)


def test_json_round_trips() -> None:
    card = build_scorecard(_suite([_result()]))
    assert json.loads(to_json(card))["candidate"]["name"] == "candidate"


def test_markdown_has_every_pipeline_row() -> None:
    md = to_markdown(build_scorecard(_suite([_result()])))
    for name in ("candidate", "no-bundle", "always-cheap", "always-best", "random-tier"):
        assert f"| {name} |" in md
    assert md.index("| candidate |") < md.index("| no-bundle |")


def test_markdown_labels_dollars_routing_only() -> None:
    md = to_markdown(build_scorecard(_suite([_result()])))
    assert md.startswith("# Switchboard eval scorecard")
    assert "$ routing-only" in md
    assert "visible tool-def tokens" in md
    assert NOTE in md


def test_synthetic_note_only_when_synthetic() -> None:
    assert "Synthetic responses" not in to_markdown(build_scorecard(_suite([_result()])))
    md = to_markdown(build_scorecard(_suite([_result(synthetic=True), _result()])))
    assert (
        "Synthetic responses: 1 of 6 replayed responses are hand-written, "
        "not recorded from a model." in md
    )


def test_all_unscorable_pipeline() -> None:
    dead = _result(ok=None, cost=None, recall5=None, exposed=None, calls=0, valid=0)
    card = build_scorecard(_suite([dead]))
    assert card.candidate.routing_accuracy is None
    assert card.candidate.total_cost == 0.0
    assert card.candidate.cost_per_task is None
    assert card.candidate.valid_rate is None
    assert card.targets["valid_rate>=0.98"] is None
    assert "## Targets" in to_markdown(card)
