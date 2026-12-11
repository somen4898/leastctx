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
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function") or {}
        name = fn.get("name") if isinstance(fn, Mapping) else None
        arguments = fn.get("arguments") if isinstance(fn, Mapping) else None
        raw: str
        args: dict[str, Any] | None
        if isinstance(arguments, Mapping):
            raw, args = json.dumps(arguments), dict(arguments)
        elif isinstance(arguments, str):
            raw, args = arguments, _parse_args(arguments)
        else:
            raw, args = "", None
        calls.append(ToolCall(name if isinstance(name, str) else "", raw, args))
    return calls


def recorded(record: EvalRecord, model: str) -> RecordedResponse | None:
    return record.responses.get(model)
