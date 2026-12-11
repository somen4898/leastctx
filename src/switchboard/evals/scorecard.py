"""Aggregate per-record results into a scorecard, rendered as markdown or JSON."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from switchboard.evals.pipeline import RecordResult
from switchboard.evals.scorers import sensitivity_hint

TargetStatus = Literal["pass", "fail", "not measured", "not exercised"]
NOTE = (
    "Dollar columns are the replayed cost of the chosen model only (routing). "
    "Tool-selection savings are not priced; compare visible tool-def tokens instead."
)


@dataclass(frozen=True)
class PipelineSummary:
    name: str
    records: int
    unscorable: int
    synthetic_responses: int
    routing_accuracy: float | None
    exposed_recall: float | None
    reachable_recall: float | None
    precision: float | None
    visible_tool_tokens_mean: float | None
    total_cost: float
    cost_per_task: float | None
    cache_read_cost: float
    cache_creation_cost: float
    calls: int
    valid_rate: float | None
    blocked: int
    changes: int
    leaks_raw: int
    leaks: int
    leakage_reduction: float | None
    sensitivity_hint: float | None
    overhead_ms_p50: float | None
    overhead_ms_p95: float | None
    models: dict[str, int]


@dataclass(frozen=True)
class Scorecard:
    candidate: PipelineSummary
    baselines: tuple[PipelineSummary, ...]
    search_recall_at_5: float | None
    same_as_candidate: tuple[str, ...]
    targets: dict[str, TargetStatus]


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _percentile(values: Sequence[float], q: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def summarize(name: str, results: Sequence[RecordResult]) -> PipelineSummary:
    costs = [r.cost for r in results]
    total_cost = sum(c.total_cost for c in costs)
    leaks_raw = sum(r.leaks_raw for r in results)
    leaks = sum(r.leaks for r in results)
    calls = sum(r.calls for r in results)
    overheads = [r.overhead_ms for r in results]
    return PipelineSummary(
        name=name,
        records=len(results),
        unscorable=sum(1 for r in results if not r.recorded),
        synthetic_responses=sum(1 for r in results if r.synthetic),
        routing_accuracy=(
            sum(1 for r in results if r.routed_ok) / len(results) if results else None
        ),
        exposed_recall=_mean([r.tools.exposed_recall for r in results]),
        reachable_recall=_mean([r.tools.reachable_recall for r in results]),
        precision=_mean([r.tools.precision for r in results]),
        visible_tool_tokens_mean=_mean([float(r.tools.visible_tool_tokens) for r in results]),
        total_cost=total_cost,
        cost_per_task=total_cost / len(results) if results else None,
        cache_read_cost=sum(c.cache_read_cost for c in costs),
        cache_creation_cost=sum(c.cache_creation_cost for c in costs),
        calls=calls,
        valid_rate=sum(r.valid_calls for r in results) / calls if calls else None,
        blocked=sum(r.blocked for r in results),
        changes=sum(r.changes for r in results),
        leaks_raw=leaks_raw,
        leaks=leaks,
        leakage_reduction=1 - leaks / leaks_raw if leaks_raw > 0 else None,
        sensitivity_hint=sensitivity_hint([(r.model, r.sensitive) for r in results]),
        overhead_ms_p50=_percentile(overheads, 50),
        overhead_ms_p95=_percentile(overheads, 95),
        models=dict(Counter(r.model for r in results)),
    )


def _at_least(value: float | None, threshold: float) -> TargetStatus:
    if value is None:
        return "not measured"
    return "pass" if value >= threshold else "fail"


def _valid_rate_status(candidate: PipelineSummary) -> TargetStatus:
    if candidate.valid_rate is None:
        return "not measured"
    if candidate.changes == 0:
        return "not exercised"
    return _at_least(candidate.valid_rate, 0.98)


def _decisions(r: RecordResult) -> tuple[object, ...]:
    return (r.model, r.plan, r.calls, r.valid_calls, r.blocked, r.leaks, r.changes)


def build_scorecard(results: Mapping[str, Sequence[RecordResult]]) -> Scorecard:
    if not results:
        raise ValueError("no pipeline results")
    summaries = [summarize(name, rs) for name, rs in results.items()]
    candidate, baselines = summaries[0], tuple(summaries[1:])
    candidate_decisions = [_decisions(r) for r in next(iter(results.values()))]
    same = tuple(
        s.name for s in baselines if [_decisions(r) for r in results[s.name]] == candidate_decisions
    )
    recall = _mean([r.recall_at_5 for r in next(iter(results.values()))])
    return Scorecard(
        candidate=candidate,
        baselines=baselines,
        search_recall_at_5=recall,
        same_as_candidate=same,
        targets={
            "leakage_reduction>=0.80": _at_least(candidate.leakage_reduction, 0.80),
            "valid_rate>=0.98": _valid_rate_status(candidate),
            "tool_recall@5>=0.95": _at_least(recall, 0.95),
        },
    )


def to_json(card: Scorecard) -> str:
    return json.dumps(asdict(card), indent=2, sort_keys=True)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


_HEADERS = (
    "pipeline",
    "routing acc",
    "unscorable",
    "exposed recall",
    "reachable recall",
    "precision",
    "visible tool-def tokens",
    "$ routing-only total",
    "$/task",
    "$ cache read",
    "valid rate",
    "blocked",
    "leaks (raw→min)",
    "leak reduction",
    "sensitivity hint",
    "overhead p50/p95 ms",
)


def _row(s: PipelineSummary) -> list[str]:
    return [
        s.name,
        _pct(s.routing_accuracy),
        str(s.unscorable),
        _pct(s.exposed_recall),
        _pct(s.reachable_recall),
        _pct(s.precision),
        _num(s.visible_tool_tokens_mean),
        _usd(s.total_cost),
        _usd(s.cost_per_task),
        _usd(s.cache_read_cost),
        _pct(s.valid_rate),
        str(s.blocked),
        f"{s.leaks_raw}→{s.leaks}",
        _pct(s.leakage_reduction),
        _pct(s.sensitivity_hint),
        f"{_num(s.overhead_ms_p50)}/{_num(s.overhead_ms_p95)}",
    ]


def _verdict(status: TargetStatus, value: float | None) -> str:
    shown = _pct(value)
    if status in ("pass", "fail"):
        return f"{status.upper()} ({shown})"
    if status == "not exercised" and value is not None:
        return f"{status} ({shown})"
    return status


def to_markdown(card: Scorecard) -> str:
    pipelines = (card.candidate, *card.baselines)
    lines = [
        "# Switchboard eval scorecard",
        "",
        "| " + " | ".join(_HEADERS) + " |",
        "|" + "|".join(["---"] * len(_HEADERS)) + "|",
        *("| " + " | ".join(_row(s)) + " |" for s in pipelines),
        "",
        NOTE,
    ]
    synthetic = sum(s.synthetic_responses for s in pipelines)
    if synthetic:
        replayed = sum(s.records - s.unscorable for s in pipelines)
        lines += [
            "",
            f"Synthetic responses: {synthetic} of {replayed} replayed responses "
            "are hand-written, not recorded from a model.",
        ]
    c = card.candidate
    if c.unscorable:
        lines += [
            "",
            f"Warning: the candidate picked a model with no recording on {c.unscorable} "
            f"of {c.records} records; those records are charged at their most expensive "
            "recorded response and have no tool calls to score.",
        ]
    if card.same_as_candidate:
        lines += [
            "",
            "Note: the candidate made the same decisions as "
            f"{', '.join(card.same_as_candidate)} on every record, so those rows show "
            "no difference (are the default no-op plug-ins configured?).",
        ]
    t = card.targets
    lines += [
        "",
        "Tool search recall@5: "
        + (
            _pct(card.search_recall_at_5)
            if card.search_recall_at_5 is not None
            else "not measured (no --tool-search given)"
        ),
    ]
    lines += [
        "",
        "## Targets",
        "",
        f"- leakage reduction ≥ 80%: {_verdict(t['leakage_reduction>=0.80'], c.leakage_reduction)}",
        f"- valid-call rate ≥ 98%: {_verdict(t['valid_rate>=0.98'], c.valid_rate)}",
        f"- tool recall@5 ≥ 95%: {_verdict(t['tool_recall@5>=0.95'], card.search_recall_at_5)}",
        "",
    ]
    return "\n".join(lines)
