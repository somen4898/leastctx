"""A router, tool selector and minimizer wired together, and the replay runner."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from switchboard.core.interfaces import Minimizer, Router, ToolSelector
from switchboard.core.types import (
    ChatRequest,
    MinimizerBlocked,
    Provider,
    Session,
    ToolDef,
    ToolPlan,
    Trust,
)
from switchboard.evals.records import Cost, EvalRecord
from switchboard.evals.replay import recorded, tool_calls
from switchboard.evals.scorers import (
    ToolScores,
    ToolSearch,
    call_valid,
    count_leaks,
    last_user_text,
    recall_at_k,
    routed_ok,
    score_tools,
)
from switchboard.gateway.providers import search_family
from switchboard.tools.bm25 import BM25Index


@dataclass(frozen=True)
class Pipeline:
    name: str
    router: Router
    selector: ToolSelector
    minimizer: Minimizer


@dataclass(frozen=True)
class RecordResult:
    record_id: str
    model: str
    sensitive: bool
    routed_ok: bool
    recorded: bool
    plan: ToolPlan
    tools: ToolScores
    recall_at_5: float | None
    cost: Cost
    synthetic: bool
    calls: int
    valid_calls: int
    blocked: int
    changes: int
    leaks_raw: int
    leaks: int
    overhead_ms: float


def bm25_tool_search(query: str, tools: Sequence[ToolDef]) -> list[str]:
    """The default ToolSearch: the tools package's BM25 index, top 5."""
    return BM25Index(tools).search(query, k=5)


def _openai_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("inputSchema", {"type": "object"}),
        },
    }


def run_record(
    pipeline: Pipeline,
    record: EvalRecord,
    *,
    client_model: str,
    trust_for: Callable[[str], Trust],
    search: ToolSearch | None = bm25_tool_search,
    provider_for: Callable[[str], Provider] = search_family,
) -> RecordResult:
    session = Session(record.id, last_active=0.0)
    request = ChatRequest(
        record.id,
        {
            "model": client_model,
            "messages": record.messages,
            "tools": [_openai_tool(t) for t in record.tools],
        },
    )
    start = time.perf_counter()
    choice = pipeline.router.pick(request, session)
    plan = pipeline.selector.plan(record.tools, provider_for(choice.model), session)
    overhead = time.perf_counter() - start

    response = recorded(record, choice.model)
    calls = valid_calls = blocked = changes = leaks_raw = leaks = 0
    if response is not None:
        spans = record.sensitive_spans
        by_name = record.tool_by_name
        for call in tool_calls(response.output):
            calls += 1
            tool_def = by_name.get(call.name)
            if tool_def is None or call.args is None:
                found = count_leaks(call.raw_arguments, call.name, spans)
                leaks_raw += found
                leaks += found
                continue
            leaks_raw += count_leaks(call.args, call.name, spans)
            start = time.perf_counter()
            try:
                minimized, made = pipeline.minimizer.minimize(
                    tool_def, call.args, trust_for(call.name)
                )
            except MinimizerBlocked:
                overhead += time.perf_counter() - start
                blocked += 1
                changes += 1
                continue
            overhead += time.perf_counter() - start
            changes += sum(1 for c in made if c.action != "keep")
            leaks += count_leaks(minimized, call.name, spans)
            if call_valid(tool_def, call.args, minimized, spans):
                valid_calls += 1

    recall = None
    if search is not None:
        recall = recall_at_k(
            search(last_user_text(record.messages), record.tools), record.expected_tools
        )
    if response is not None:
        cost = response.cost
    else:
        cost = max(record.responses.values(), key=lambda r: r.cost.total_cost).cost
    return RecordResult(
        record_id=record.id,
        model=choice.model,
        sensitive=bool(record.sensitive_spans),
        routed_ok=routed_ok(choice.model, record),
        recorded=response is not None,
        plan=plan,
        tools=score_tools(plan, record),
        recall_at_5=recall,
        cost=cost,
        synthetic=response is not None and response.source == "synthetic",
        calls=calls,
        valid_calls=valid_calls,
        blocked=blocked,
        changes=changes,
        leaks_raw=leaks_raw,
        leaks=leaks,
        overhead_ms=overhead * 1000.0,
    )


def run_suite(
    candidate: Pipeline,
    baselines: Sequence[Pipeline],
    records: Sequence[EvalRecord],
    *,
    client_model: str,
    trust_for: Callable[[str], Trust],
    search: ToolSearch | None = bm25_tool_search,
    provider_for: Callable[[str], Provider] = search_family,
) -> dict[str, list[RecordResult]]:
    names = [p.name for p in baselines]
    if candidate.name in names or len(set(names)) != len(names):
        raise ValueError(
            f"pipeline names must be unique; got candidate '{candidate.name}' and baselines {names}"
        )
    return {
        pipeline.name: [
            run_record(
                pipeline,
                record,
                client_model=client_model,
                trust_for=trust_for,
                search=search,
                provider_for=provider_for,
            )
            for record in records
        ]
        for pipeline in (candidate, *baselines)
    }
