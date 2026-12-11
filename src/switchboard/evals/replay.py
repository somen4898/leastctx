"""Helpers for reading recorded responses."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from switchboard.evals.records import EvalRecord, RecordedResponse


@dataclass(frozen=True)
class ToolCall:
    name: str
    raw_arguments: str
    args: dict[str, Any] | None
    """Parsed arguments; None when ``raw_arguments`` is not a JSON object."""


def _parse_args(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def tool_calls(output: Mapping[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for call in output.get("tool_calls") or []:
        fn = call["function"]
        raw = fn.get("arguments") or ""
        calls.append(ToolCall(fn["name"], raw, _parse_args(raw)))
    return calls


def recorded(record: EvalRecord, model: str) -> RecordedResponse | None:
    return record.responses.get(model)
