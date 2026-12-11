from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchboard.evals.records import DatasetError, load_dataset, parse_dataset

SEND_EMAIL: dict[str, Any] = {
    "name": "send_email",
    "description": "Send an email.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "to": {"type": "string", "format": "email", "description": "Recipient address"},
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["to"],
    },
}

WEB_SEARCH: dict[str, Any] = {
    "name": "web_search",
    "description": "Search the web.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "filters": {
                "type": "object",
                "properties": {"after": {"type": "string", "format": "date"}},
            },
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query"],
    },
}


def _response(model_cost: float) -> dict[str, Any]:
    return {
        "output": {"role": "assistant", "content": "ok"},
        "cost": {"total_cost": model_cost},
    }


def _record(**overrides: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": "r1",
        "messages": [{"role": "user", "content": "Email ana about lunch"}],
        "tools": [SEND_EMAIL, WEB_SEARCH],
        "expected_tools": ["send_email"],
        "acceptable_models": ["cheap"],
        "responses": {"cheap": _response(0.001), "best": _response(0.01)},
    }
    rec.update(overrides)
    return rec


def _line(**overrides: Any) -> str:
    return json.dumps(_record(**overrides))


def test_parses_valid_line() -> None:
    records = parse_dataset([_line()], "data.jsonl")
    assert len(records) == 1
    assert records[0].id == "r1"
    assert records[0].responses["cheap"].cost.cache_read_cost == 0.0
    assert set(records[0].tool_by_name) == {"send_email", "web_search"}


def test_cost_ignores_unknown_litellm_keys() -> None:
    resp = _response(0.001)
    resp["cost"]["margin_total_amount"] = 0
    records = parse_dataset([_line(responses={"cheap": resp})], "data.jsonl")
    assert records[0].responses["cheap"].cost.total_cost == 0.001


def test_blank_lines_skipped() -> None:
    records = parse_dataset(["", _line(), "   ", _line(id="r2"), ""], "data.jsonl")
    assert [r.id for r in records] == ["r1", "r2"]


def test_bad_json_reports_line() -> None:
    with pytest.raises(DatasetError) as exc:
        parse_dataset([_line(), "{not json"], "data.jsonl")
    assert str(exc.value).startswith("data.jsonl:2:")


def test_duplicate_id_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset([_line(), _line()], "data.jsonl")


def test_unknown_expected_tool_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset([_line(expected_tools=["nope"])], "data.jsonl")


def test_unknown_allowed_tool_rejected() -> None:
    span = {"text": "ana@example.com", "data_type": "email", "allowed_tools": ["nope"]}
    with pytest.raises(DatasetError):
        parse_dataset([_line(sensitive_spans=[span])], "data.jsonl")


def test_extra_field_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset([_line(surprise=1)], "data.jsonl")


def test_empty_dataset_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset(["", "  "], "data.jsonl")


def test_load_dataset_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(_line() + "\n", encoding="utf-8")
    assert [r.id for r in load_dataset(path)] == ["r1"]


def test_unknown_data_type_rejected() -> None:
    span = {"text": "123-45-6789", "data_type": "ssn"}
    with pytest.raises(DatasetError):
        parse_dataset([_line(sensitive_spans=[span])], "data.jsonl")


def test_empty_tools_list_ok() -> None:
    records = parse_dataset([_line(tools=[], expected_tools=[])], "data.jsonl")
    assert records[0].tools == []
    assert records[0].expected_tools == ()


def test_unicode_round_trip(tmp_path: Path) -> None:
    text = "José Müller, Straße 5"
    span = {"text": text, "data_type": "street_address", "allowed_tools": ["send_email"]}
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps(_record(sensitive_spans=[span]), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    assert load_dataset(path)[0].sensitive_spans[0].text == text


def test_source_defaults_to_recorded() -> None:
    records = parse_dataset([_line()], "data.jsonl")
    assert records[0].responses["cheap"].source == "recorded"


def test_tool_without_name_rejected() -> None:
    tool = {"description": "x", "inputSchema": {"type": "object"}}
    with pytest.raises(DatasetError) as exc:
        parse_dataset([_line(tools=[tool], expected_tools=[])], "data.jsonl")
    assert str(exc.value).startswith("data.jsonl:1:")


def test_non_object_line_rejected() -> None:
    with pytest.raises(DatasetError) as exc:
        parse_dataset(["[1, 2]"], "data.jsonl")
    assert str(exc.value).startswith("data.jsonl:1:")


def test_validation_error_omits_span_text() -> None:
    secret = "ana.secret@example.com"
    span = {"text": secret, "data_type": "ssn"}
    with pytest.raises(DatasetError) as exc:
        parse_dataset([_line(sensitive_spans=[span])], "data.jsonl")
    message = str(exc.value)
    assert secret not in message
    assert message.startswith("data.jsonl:1: ")
    assert "sensitive_spans.0.data_type" in message


def test_validation_error_omits_bad_cost_value() -> None:
    resp = _response(0.001)
    resp["cost"]["total_cost"] = "ana.secret@example.com"
    with pytest.raises(DatasetError) as exc:
        parse_dataset([_line(responses={"cheap": resp})], "data.jsonl")
    message = str(exc.value)
    assert "ana.secret@example.com" not in message
    assert "responses.cheap.cost.total_cost" in message


def test_empty_responses_rejected() -> None:
    with pytest.raises(DatasetError) as exc:
        parse_dataset([_line(responses={})], "data.jsonl")
    assert "responses" in str(exc.value)
