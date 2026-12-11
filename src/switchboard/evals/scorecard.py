"""Aggregate per-record results into a scorecard, rendered as markdown or JSON."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from switchboard.evals.pipeline import RecordResult
from switchboard.evals.scorers import sensitivity_hint

NO_BUNDLE = "no-bundle"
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
    recall_at_5: float | None
    visible_tool_tokens_mean: float | None
    total_cost: float
    cost_per_task: float | None
    cache_read_cost: float
    cache_creation_cost: float
    calls: int
    valid_rate: float | None
    blocked: int
    leaks_raw: int
    leaks: int
    sensitivity_hint: float | None
    overhead_ms_p50: float | None
    overhead_ms_p95: float | None
    models: dict[str, int]


@dataclass(frozen=True)
class Scorecard:
    candidate: PipelineSummary
    baselines: tuple[PipelineSummary, ...]
    leakage_reduction: float | None
    targets: dict[str, bool | None]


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
    scorable = [r for r in results if r.routed_ok is not None]
    costs = [r.cost for r in scorable if r.cost is not None]
    total_cost = sum(c.total_cost for c in costs)
    calls = sum(r.calls for r in results)
    overheads = [r.overhead_ms for r in results]
    return PipelineSummary(
        name=name,
        records=len(results),
        unscorable=len(results) - len(scorable),
        synthetic_responses=sum(1 for r in results if r.synthetic),
        routing_accuracy=(
            sum(1 for r in scorable if r.routed_ok) / len(scorable) if scorable else None
        ),
        exposed_recall=_mean([r.tools.exposed_recall for r in results]),
        reachable_recall=_mean([r.tools.reachable_recall for r in results]),
        precision=_mean([r.tools.precision for r in results]),
        recall_at_5=_mean([r.recall_at_5 for r in results]),
        visible_tool_tokens_mean=_mean([float(r.tools.visible_tool_tokens) for r in results]),
        total_cost=total_cost,
        cost_per_task=total_cost / len(scorable) if scorable else None,
        cache_read_cost=sum(c.cache_read_cost for c in costs),
        cache_creation_cost=sum(c.cache_creation_cost for c in costs),
        calls=calls,
        valid_rate=sum(r.valid_calls for r in results) / calls if calls else None,
        blocked=sum(r.blocked for r in results),
        leaks_raw=sum(r.leaks_raw for r in results),
        leaks=sum(r.leaks for r in results),
        sensitivity_hint=sensitivity_hint([(r.model, r.sensitive) for r in results]),
        overhead_ms_p50=_percentile(overheads, 50),
        overhead_ms_p95=_percentile(overheads, 95),
        models=dict(Counter(r.model for r in results)),
    )


def _at_least(value: float | None, threshold: float) -> bool | None:
    return None if value is None else value >= threshold


def build_scorecard(results: Mapping[str, Sequence[RecordResult]]) -> Scorecard:
    summaries = [summarize(name, rs) for name, rs in results.items()]
    candidate, baselines = summaries[0], tuple(summaries[1:])
    no_bundle = next(s for s in summaries if s.name == NO_BUNDLE)
    reduction = 1 - candidate.leaks / no_bundle.leaks_raw if no_bundle.leaks_raw > 0 else None
    return Scorecard(
        candidate=candidate,
        baselines=baselines,
        leakage_reduction=reduction,
        targets={
            "leakage_reduction>=0.80": _at_least(reduction, 0.80),
            "valid_rate>=0.98": _at_least(candidate.valid_rate, 0.98),
            "tool_recall@5>=0.95": _at_least(candidate.recall_at_5, 0.95),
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
    "recall@5",
    "visible tool-def tokens",
    "$ routing-only total",
    "$/task",
    "$ cache read",
    "valid rate",
    "blocked",
    "leaks (raw→min)",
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
        _pct(s.recall_at_5),
        _num(s.visible_tool_tokens_mean),
        _usd(s.total_cost),
        _usd(s.cost_per_task),
        _usd(s.cache_read_cost),
        _pct(s.valid_rate),
        str(s.blocked),
        f"{s.leaks_raw}→{s.leaks}",
        _pct(s.sensitivity_hint),
        f"{_num(s.overhead_ms_p50)}/{_num(s.overhead_ms_p95)}",
    ]


def _verdict(passed: bool | None, value: float | None) -> str:
    label = "n/a" if passed is None else "PASS" if passed else "FAIL"
    return f"{label} ({_pct(value)})"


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
    t = card.targets
    c = card.candidate
    lines += [
        "",
        "## Targets",
        "",
        f"- leakage reduction ≥ 80%: "
        f"{_verdict(t['leakage_reduction>=0.80'], card.leakage_reduction)}",
        f"- valid-call rate ≥ 98%: {_verdict(t['valid_rate>=0.98'], c.valid_rate)}",
        f"- tool recall@5 ≥ 95%: {_verdict(t['tool_recall@5>=0.95'], c.recall_at_5)}",
        "",
    ]
    return "\n".join(lines)
