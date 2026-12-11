"""Eval record format and JSONL dataset loader."""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from switchboard.core import SensitiveDataType

_STRICT = ConfigDict(extra="forbid", frozen=True)


class DatasetError(ValueError):
    """A dataset line or the dataset as a whole is invalid."""


class Cost(BaseModel):
    """Mirrors LiteLLM ``cost_breakdown``; unknown keys are ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    total_cost: float
    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_read_cost: float = 0.0
    cache_creation_cost: float = 0.0


class RecordedResponse(BaseModel):
    model_config = _STRICT

    output: dict[str, Any]
    usage: dict[str, Any] = Field(default_factory=dict)
    cost: Cost
    source: Literal["recorded", "synthetic"] = "recorded"


class SensitiveSpan(BaseModel):
    model_config = _STRICT

    text: str = Field(min_length=1)
    data_type: SensitiveDataType
    allowed_tools: tuple[str, ...] = ()


class EvalRecord(BaseModel):
    model_config = _STRICT

    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    expected_tools: tuple[str, ...]
    acceptable_models: tuple[str, ...]
    responses: dict[str, RecordedResponse]
    sensitive_spans: tuple[SensitiveSpan, ...] = ()

    @model_validator(mode="after")
    def _tool_names_exist(self) -> EvalRecord:
        if not self.responses:
            raise ValueError("responses must have at least one model")
        for t in self.tools:
            if not isinstance(t.get("name"), str):
                raise ValueError("each tool needs a string 'name'")
        names = {t["name"] for t in self.tools}
        unknown = [n for n in self.expected_tools if n not in names]
        for span in self.sensitive_spans:
            unknown.extend(n for n in span.allowed_tools if n not in names)
        if unknown:
            raise ValueError(f"unknown tool names: {sorted(set(unknown))}")
        return self

    @property
    def tool_by_name(self) -> dict[str, dict[str, Any]]:
        return {t["name"]: t for t in self.tools}


def _describe(e: ValidationError) -> str:
    """Location and message per error; pydantic's own text would echo input values."""
    errors = e.errors(include_url=False, include_input=False, include_context=False)
    return "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in errors)


def parse_dataset(lines: Iterable[str], source: str) -> list[EvalRecord]:
    records: list[EvalRecord] = []
    seen: set[str] = set()
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = EvalRecord.model_validate(json.loads(line))
        except json.JSONDecodeError as e:
            raise DatasetError(f"{source}:{lineno}: invalid JSON: {e}") from e
        except ValidationError as e:
            raise DatasetError(f"{source}:{lineno}: {_describe(e)}") from e
        if record.id in seen:
            raise DatasetError(f"{source}:{lineno}: duplicate id {record.id!r}")
        seen.add(record.id)
        records.append(record)
    if not records:
        raise DatasetError(f"{source}: dataset has no records")
    return records


def load_dataset(path: Path) -> list[EvalRecord]:
    with path.open(encoding="utf-8") as f:
        return parse_dataset(f, str(path))


def load_seed_dataset() -> list[EvalRecord]:
    seed = resources.files("switchboard.evals").joinpath("data/seed.jsonl")
    with seed.open(encoding="utf-8") as f:
        return parse_dataset(f, "seed.jsonl")
