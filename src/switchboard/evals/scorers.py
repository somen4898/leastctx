"""Pure per-record scorers."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jsonschema.validators import validator_for

from switchboard.core.types import ToolDef, ToolPlan
from switchboard.evals.records import EvalRecord, SensitiveSpan

ToolSearch = Callable[[str, Sequence[ToolDef]], Sequence[str]]


@dataclass(frozen=True)
class ToolScores:
    exposed_recall: float | None
    reachable_recall: float | None
    precision: float | None
    visible_tool_tokens: int


def routed_ok(model: str, record: EvalRecord) -> bool:
    return model in record.acceptable_models


def score_tools(plan: ToolPlan, record: EvalRecord) -> ToolScores:
    by_name = record.tool_by_name
    expected = set(record.expected_tools)
    loaded = set(plan.always_loaded)
    visible = [n for n in dict.fromkeys(plan.always_loaded) if n in by_name]
    tokens = sum(len(json.dumps(by_name[n], sort_keys=True)) // 4 for n in visible)
    return ToolScores(
        exposed_recall=len(expected & loaded) / len(expected) if expected else None,
        reachable_recall=(
            len(expected & (loaded | set(plan.deferred))) / len(expected) if expected else None
        ),
        precision=len(expected & set(visible)) / len(visible) if visible else None,
        visible_tool_tokens=tokens,
    )


def recall_at_k(ranked: Sequence[str], expected: Sequence[str], k: int = 5) -> float | None:
    if not expected:
        return None
    top = set(ranked[:k])
    return sum(1 for name in expected if name in top) / len(expected)


def last_user_text(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                b["text"]
                for b in content
                if isinstance(b, Mapping)
                and b.get("type") == "text"
                and isinstance(b.get("text"), str)
            )
        return ""
    return ""


def _string_leaves(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [leaf for v in value.values() for leaf in _string_leaves(v)]
    if isinstance(value, list | tuple):
        return [leaf for v in value for leaf in _string_leaves(v)]
    return []


def _occurs(text: str, leaves: Sequence[str]) -> bool:
    return any(text in leaf for leaf in leaves)


def count_leaks(value: Any, tool_name: str, spans: Sequence[SensitiveSpan]) -> int:
    leaves = _string_leaves(value)
    return sum(1 for s in spans if tool_name not in s.allowed_tools and _occurs(s.text, leaves))


def call_valid(
    tool_def: Mapping[str, Any],
    raw_args: Mapping[str, Any],
    minimized: Mapping[str, Any],
    spans: Sequence[SensitiveSpan],
) -> bool:
    schema = tool_def.get("inputSchema", {})
    if not validator_for(schema)(schema).is_valid(minimized):
        return False
    raw_leaves = _string_leaves(raw_args)
    kept_leaves = _string_leaves(minimized)
    return all(
        _occurs(s.text, kept_leaves)
        for s in spans
        if tool_def["name"] in s.allowed_tools and _occurs(s.text, raw_leaves)
    )


def sensitivity_hint(pairs: Sequence[tuple[str, bool]]) -> float | None:
    sensitive = Counter(model for model, is_sensitive in pairs if is_sensitive)
    plain = Counter(model for model, is_sensitive in pairs if not is_sensitive)
    if not sensitive or not plain:
        return None
    n_s, n_p = sum(sensitive.values()), sum(plain.values())
    models = sensitive.keys() | plain.keys()
    return 0.5 * sum(abs(sensitive[m] / n_s - plain[m] / n_p) for m in models)
