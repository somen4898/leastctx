from __future__ import annotations

import base64
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import jsonschema
import pytest

from leastctx.core import MinimizerBlocked, ToolDef, Trust
from leastctx.core.contracts._network import block_network
from leastctx.core.contracts.minimizer import CASES, TRUST_LEVELS, WEB_SEARCH, leaves
from leastctx.minimizer import PolicyMinimizer

M = PolicyMinimizer(salt=b"\x00" * 32)

SEND_SMS: ToolDef = {
    "name": "send_sms",
    "inputSchema": {
        "type": "object",
        "properties": {
            "to": {"type": "string", "description": "Recipient phone number"},
            "body": {"type": "string"},
        },
        "required": ["to", "body"],
    },
}

CREATE_TICKET: ToolDef = {
    "name": "create_ticket",
    "inputSchema": {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string"},
            "description": {"type": "string"},
        },
        "required": ["customer_id", "description"],
    },
}

BOOK_FLIGHT: ToolDef = {
    "name": "book_flight",
    "inputSchema": {
        "type": "object",
        "$defs": {
            "Passenger": {
                "type": "object",
                "properties": {
                    "first_name": {"type": "string"},
                    "email": {"type": "string", "format": "email"},
                    "dob": {"type": "string", "format": "date"},
                },
                "required": ["first_name"],
            }
        },
        "properties": {
            "passenger": {"$ref": "#/$defs/Passenger"},
            "notes": {"type": ["string", "null"]},
            "payment": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "visa"},
                            "card_number": {"type": "string"},
                        },
                        "required": ["kind"],
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "invoice"},
                            "po_number": {"type": "string"},
                        },
                        "required": ["kind", "po_number"],
                    },
                ]
            },
        },
        "required": ["passenger"],
    },
}

HTTP_GET: ToolDef = {
    "name": "http_get",
    "inputSchema": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "format": "uri"},
            "headers": {"type": "object", "additionalProperties": {"type": "string"}},
        },
        "required": ["url"],
    },
}

GLUE: ToolDef = {
    "name": "glue_search",
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "note": {"type": "string"}},
    },
}

OPEN_MAP: ToolDef = {
    "name": "open_map",
    "inputSchema": {"type": "object", "additionalProperties": True},
}

NUMBERS: ToolDef = {
    "name": "numbers",
    "inputSchema": {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "nothing": {"type": "null"},
            "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            "mixed": {"type": "array"},
        },
    },
}

# A made-up token, built here so the source holds no token-shaped literal.
JWT = ".".join(
    base64.urlsafe_b64encode(part).rstrip(b"=").decode()
    for part in (b'{"alg":"HS256"}', b'{"sub":"123456"}', b"signature123")
)

FIXTURES: list[tuple[str, ToolDef, dict[str, Any]]] = [
    ("contract_send_email", *CASES[0]),
    ("contract_web_search_dob", *CASES[1]),
    ("contract_web_search_plain", *CASES[2]),
    (
        "send_sms",
        SEND_SMS,
        {"to": "+1 415 555 0134", "body": "Pay with card 4111 1111 1111 1111 by Friday."},
    ),
    (
        "create_ticket",
        CREATE_TICKET,
        {
            "customer_id": "CUST-1042",
            "description": "SSN 123-45-6789, lives at 221 Baker Street, wants a refund.",
            "priority_override": "urgent",
        },
    ),
    (
        "book_flight",
        BOOK_FLIGHT,
        {
            "passenger": {
                "first_name": "Ana",
                "email": "ana.lopez@example.com",
                "dob": "1990-05-12",
            },
            "notes": None,
            "payment": {"kind": "visa", "card_number": "4111 1111 1111 1111"},
        },
    ),
    (
        "book_flight_invoice",
        BOOK_FLIGHT,
        {
            "passenger": {"first_name": "Ben"},
            "notes": "Window seat, contact ben@example.com",
            "payment": {"kind": "invoice", "po_number": "PO-7731"},
        },
    ),
    (
        "http_get",
        HTTP_GET,
        {
            "url": "https://api.example.com/v1/items",
            "headers": {"Authorization": f"Bearer {JWT}", "Accept": "application/json"},
        },
    ),
    (
        "glue_email_secret",
        GLUE,
        {"query": "ana@exa sk-live-abcdef0123456789 mple.com"},
    ),
    (
        "glue_card_secret",
        GLUE,
        {"query": "4111 1111 sk-live-abcdef0123456789 1111 1111"},
    ),
    ("no_input_schema", {"name": "bare"}, {"q": "ana@example.com", "n": 3}),
    ("empty_input_schema", {"name": "empty", "inputSchema": {}}, {"q": "ana@example.com"}),
    (
        "unicode_and_slash_keys",
        OPEN_MAP,
        {
            "名前": "Ana López",
            "a/b": "mail ana@example.com",
            "x~y": "call +1 415 555 0134",
            "nested/key": {"é": "sk-live-abcdef0123456789"},
        },
    ),
    (
        "idn_and_plus_emails",
        WEB_SEARCH,
        {"query": "contact josé@exämple.com or ana+news@example.org about the trip"},
    ),
    ("empty_args", NUMBERS, {}),
    (
        "non_string_leaves",
        NUMBERS,
        {
            "count": 3,
            "ratio": 0.5,
            "flag": True,
            "nothing": None,
            "matrix": [[1, 2], [3, 4]],
            "mixed": [1, None, False, ["a", ["b"]], {"k": 2}],
        },
    ),
]

IDS = [name for name, _, _ in FIXTURES]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    block_network(monkeypatch)


@pytest.fixture(params=FIXTURES, ids=IDS)
def fixture(request: pytest.FixtureRequest) -> tuple[ToolDef, dict[str, Any]]:
    _, tool, args = request.param
    return tool, args


@pytest.fixture(params=TRUST_LEVELS)
def trust(request: pytest.FixtureRequest) -> Trust:
    value: Trust = request.param
    return value


def _schema(tool: ToolDef) -> dict[str, Any]:
    schema: dict[str, Any] = tool.get("inputSchema") or {}
    return schema


def _validate(instance: Any, schema: dict[str, Any]) -> None:
    jsonschema.validate(
        instance, schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )


def test_fixture_inputs_are_valid() -> None:
    """Inputs must be valid against their own schema, so output validity means something."""
    for name, tool, args in FIXTURES:
        try:
            _validate(args, _schema(tool))
        except jsonschema.ValidationError as e:  # pragma: no cover
            raise AssertionError(f"fixture {name} input is invalid: {e.message}") from e


def test_fixture_output_valid(fixture: tuple[ToolDef, dict[str, Any]], trust: Trust) -> None:
    tool, args = fixture
    out, _ = M.minimize(tool, args, trust)
    _validate(out, _schema(tool))


def test_fixture_idempotent(fixture: tuple[ToolDef, dict[str, Any]], trust: Trust) -> None:
    tool, args = fixture
    once, _ = M.minimize(tool, args, trust)
    twice, changes = M.minimize(tool, once, trust)
    assert twice == once
    assert all(c.action == "keep" for c in changes)


def test_fixture_never_adds(fixture: tuple[ToolDef, dict[str, Any]], trust: Trust) -> None:
    tool, args = fixture
    out, _ = M.minimize(tool, args, trust)
    in_leaves = dict(leaves(args))
    for path, value in leaves(out):
        assert path in in_leaves, f"new field {path}"
        if isinstance(value, str) and isinstance(in_leaves[path], str):
            assert len(value) <= len(in_leaves[path]), f"{path} grew"


def test_fixture_raw_values_not_in_audit(
    fixture: tuple[ToolDef, dict[str, Any]], trust: Trust
) -> None:
    tool, args = fixture
    _, changes = M.minimize(tool, args, trust)
    secrets = [v for _, v in leaves(args) if isinstance(v, str) and len(v) >= 4]
    for change in changes:
        assert len(change.value_hash) == 64
        int(change.value_hash, 16)
        audit = " ".join((change.data_type, change.action, change.detector, change.value_hash))
        for secret in secrets:
            assert secret not in audit


def test_no_fixture_blocks(fixture: tuple[ToolDef, dict[str, Any]], trust: Trust) -> None:
    tool, args = fixture
    try:
        M.minimize(tool, args, trust)
    except MinimizerBlocked as e:  # pragma: no cover
        raise AssertionError(f"default policy blocked: {e.field_path}: {e.reason}") from e


def test_speed_budget() -> None:
    calls = [(t, a, tr) for _, t, a in FIXTURES for tr in TRUST_LEVELS]
    for c in calls:
        M.minimize(*c)  # warm-up
    start = time.perf_counter()
    n = 0
    for _ in range(20):
        for c in calls:
            M.minimize(*c)
            n += 1
    assert (time.perf_counter() - start) / n < 0.015


def _large_payload() -> tuple[ToolDef, dict[str, Any], str]:
    filler = "Ünïcødé ✓ filler " * 7
    emails = [f"user{i}@example.com" for i in range(50)]
    phones = [f"+1 415 555 {i:04d}" for i in range(50)]
    dates = [f"2026-03-{i % 28 + 1:02d}" for i in range(50)]
    body = "".join(
        f"{filler}{e} {filler}{p} {filler}{d} "
        for e, p, d in zip(emails, phones, dates, strict=True)
    )
    expected = "".join(f"{filler} {filler} {filler}{d} " for d in dates)
    tags = [f"tag{i}" if i % 10 else "sk-live-abcdef0123456789" for i in range(300)]
    tool: ToolDef = {
        "name": "post_note",
        "inputSchema": {
            "type": "object",
            "properties": {
                "body": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["body"],
        },
    }
    assert len(body) > 20_000
    return tool, {"body": body, "tags": tags}, expected


def test_large_payload_speed_and_offsets(
    best_time: Callable[[Callable[[], object]], float],
) -> None:
    tool, args, expected = _large_payload()
    out, _ = M.minimize(tool, args, "third_party")  # also the warm-up
    assert best_time(partial(M.minimize, tool, args, "third_party")) < 0.030
    assert "@" not in out["body"]
    assert out["body"] == expected
    assert out["tags"].count("") == 30
    _validate(out, _schema(tool))


@pytest.mark.parametrize("blob", ["a1B2" * 12_500, "7" * 50_000, "a." * 25_000])
def test_large_single_token_free_text_is_fast(
    blob: str, best_time: Callable[[Callable[[], object]], float]
) -> None:
    t: ToolDef = {
        "name": "t",
        "inputSchema": {"type": "object", "properties": {"body": {"type": "string"}}},
    }
    M.minimize(t, {"body": blob}, "third_party")
    assert best_time(partial(M.minimize, t, {"body": blob}, "third_party")) < 0.040


def test_thousands_of_detections_are_fast(
    best_time: Callable[[Callable[[], object]], float],
) -> None:
    """Guards against quadratic behaviour, not the per-call target."""
    t: ToolDef = {
        "name": "t",
        "inputSchema": {"type": "object", "properties": {"body": {"type": "string"}}},
    }
    body = " ".join(f"10.0.{i // 250}.{i % 250}" for i in range(2000))
    out, changes = M.minimize(t, {"body": body}, "third_party")
    assert best_time(partial(M.minimize, t, {"body": body}, "third_party")) < 0.050
    assert len(changes) == 2000
    assert out["body"].strip() == ""


_ADVERSARIAL = [
    "sk-",
    "AKIA",
    "ghp_",
    "xoxb-",
    "AIza",
    "eyJa.",
    "-----BEGIN PRIVATE KEY-----",
    "a.",
    "a@",
    "a@b.",
    "1 ",
    "1-",
    "123-45-",
    "born ",
    "dob 1990-",
    "1.1.1.",
    "+1 ",
    "(415) ",
    "415-555-",
    "call ",
    "12 Main ",
    "%4",
    "\u200b",
    "\uff21",
]


@pytest.mark.parametrize("unit", _ADVERSARIAL)
def test_detector_regexes_linear_on_adversarial_input(
    unit: str, best_time: Callable[[Callable[[], object]], float]
) -> None:
    from leastctx.minimizer.detectors import detect

    blob = unit * (20_000 // len(unit))
    assert best_time(partial(detect, blob)) < 0.100
