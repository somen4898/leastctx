import json

import pytest

from switchboard.core import ToolPlan
from switchboard.evals.pipeline import RecordResult
from switchboard.evals.records import Cost
from switchboard.evals.scorecard import build_scorecard, summarize, to_json, to_markdown
from switchboard.evals.scorers import ToolScores

NOTE = (
    "Dollar columns are the replayed cost of the chosen model only (routing). "
    "Tool-selection savings are not priced; compare visible tool-def tokens instead."
)
PLAN = ToolPlan("passthrough", ("a",), ())


def _result(
    *,
    ok: bool = True,
    recorded: bool = True,
    cost: float = 1.0,
    synthetic: bool = False,
    model: str = "m",
    sensitive: bool = False,
    calls: int = 1,
    valid: int = 1,
    changes: int = 0,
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
        recorded=recorded,
        plan=PLAN,
        tools=ToolScores(exposed, exposed, 0.5, 100),
        recall_at_5=recall5,
        cost=Cost(total_cost=cost, cache_read_cost=0.25),
        synthetic=synthetic,
        calls=calls,
        valid_calls=valid,
        blocked=0,
        changes=changes,
        leaks_raw=leaks_raw,
        leaks=leaks,
        overhead_ms=2.0,
    )


def _suite(
    candidate: list[RecordResult], others: list[RecordResult] | None = None
) -> dict[str, list[RecordResult]]:
    base = others if others is not None else [_result(leaks_raw=10, leaks=10, calls=2)]
    return {
        "candidate": candidate,
        "no-bundle": base,
        "always-cheap": base,
        "always-best": base,
        "random-tier": base,
    }


def test_summarize_rates_and_costs() -> None:
    s = summarize(
        "x",
        [_result(), _result(ok=False), _result(ok=False, recorded=False, calls=0, valid=0)],
    )
    assert s.records == 3
    assert s.unscorable == 1
    assert s.routing_accuracy == pytest.approx(1 / 3)
    assert s.total_cost == 3.0
    assert s.cost_per_task == 1.0
    assert s.cache_read_cost == 0.75
    assert s.valid_rate == 1.0
    assert s.models == {"m": 3}


def test_per_pipeline_leakage_reduction_and_targets() -> None:
    card = build_scorecard(_suite([_result(leaks_raw=10, leaks=1, changes=1)]))
    assert card.candidate.leakage_reduction == pytest.approx(0.9)
    assert card.baselines[0].leakage_reduction == 0.0
    assert card.targets == {
        "leakage_reduction>=0.80": "pass",
        "valid_rate>=0.98": "pass",
        "tool_recall@5>=0.95": "pass",
    }
    assert card.candidate.changes == 1


def test_leakage_target_fails_below_threshold() -> None:
    card = build_scorecard(_suite([_result(leaks_raw=10, leaks=5, changes=1)]))
    assert card.targets["leakage_reduction>=0.80"] == "fail"


def test_no_raw_leaks_is_not_measured_never_pass() -> None:
    card = build_scorecard(_suite([_result()]))
    assert card.candidate.leakage_reduction is None
    assert card.targets["leakage_reduction>=0.80"] == "not measured"
    md = to_markdown(card)
    assert "- leakage reduction ≥ 80%: not measured" in md
    assert "PASS" not in md.split("## Targets")[1].splitlines()[2]


def test_valid_rate_not_exercised_without_changes() -> None:
    card = build_scorecard(_suite([_result(changes=0)]))
    assert card.targets["valid_rate>=0.98"] == "not exercised"
    assert "- valid-call rate ≥ 98%: not exercised (100.0%)" in to_markdown(card)


def test_valid_rate_pass_and_fail_when_exercised() -> None:
    assert build_scorecard(_suite([_result(changes=1)])).targets["valid_rate>=0.98"] == "pass"
    failing = build_scorecard(_suite([_result(changes=1, valid=0)]))
    assert failing.targets["valid_rate>=0.98"] == "fail"
    assert "- valid-call rate ≥ 98%: FAIL (0.0%)" in to_markdown(failing)


def test_valid_rate_not_measured_without_calls() -> None:
    card = build_scorecard(_suite([_result(calls=0, valid=0, changes=1)]))
    assert card.targets["valid_rate>=0.98"] == "not measured"


def test_recall_at_5_shown_once_and_not_measured_without_search() -> None:
    card = build_scorecard(_suite([_result(recall5=0.5)]))
    assert card.search_recall_at_5 == 0.5
    assert card.targets["tool_recall@5>=0.95"] == "fail"
    md = to_markdown(card)
    assert "Tool search recall@5: 50.0%" in md
    assert "| recall@5 |" not in md
    assert "recall@5 |" not in md.split("\n")[2]
    none = build_scorecard(_suite([_result(recall5=None)]))
    assert none.search_recall_at_5 is None
    assert none.targets["tool_recall@5>=0.95"] == "not measured"
    assert "Tool search recall@5: not measured (no --tool-search given)" in to_markdown(none)
    assert "- tool recall@5 ≥ 95%: not measured" in to_markdown(none)


def test_same_as_candidate_lists_identical_baselines() -> None:
    card = build_scorecard(_suite([_result()], [_result()]))
    assert card.same_as_candidate == ("no-bundle", "always-cheap", "always-best", "random-tier")
    md = to_markdown(card)
    assert (
        "Note: the candidate made the same decisions as no-bundle, always-cheap, always-best, "
        "random-tier on every record, so those rows show no difference "
        "(are the default no-op plug-ins configured?)." in md
    )


def test_same_as_candidate_empty_when_different() -> None:
    card = build_scorecard(_suite([_result(changes=1, leaks_raw=10, leaks=0)]))
    assert card.same_as_candidate == ()
    assert "same decisions" not in to_markdown(card)


def test_unscorable_warning_for_candidate() -> None:
    ghost = _result(ok=False, recorded=False, calls=0, valid=0)
    md = to_markdown(build_scorecard(_suite([ghost, _result()])))
    assert (
        "Warning: the candidate picked a model with no recording on 1 of 2 records; "
        "those records are charged at their most expensive recorded response and have "
        "no tool calls to score." in md
    )
    assert "Warning:" not in to_markdown(build_scorecard(_suite([_result()])))


def test_empty_results_rejected() -> None:
    with pytest.raises(ValueError, match="no pipeline results"):
        build_scorecard({})


def test_json_round_trips() -> None:
    card = build_scorecard(_suite([_result()]))
    data = json.loads(to_json(card))
    assert data["candidate"]["name"] == "candidate"
    assert data["same_as_candidate"] == []
    assert "recall_at_5" not in data["candidate"]


def test_markdown_has_every_pipeline_row() -> None:
    md = to_markdown(build_scorecard(_suite([_result()])))
    for name in ("candidate", "no-bundle", "always-cheap", "always-best", "random-tier"):
        assert f"| {name} |" in md
    assert md.index("| candidate |") < md.index("| no-bundle |")
    assert "leak reduction" in md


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
