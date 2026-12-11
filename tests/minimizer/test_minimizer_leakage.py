"""Spec targets measured on a labelled set of calls: leakage, validity, benign-intact."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any
from urllib.parse import unquote

import jsonschema

from switchboard.core import IdentityMinimizer, MinimizerBlocked, ToolDef, Trust
from switchboard.core.interfaces import Minimizer
from switchboard.minimizer import PolicyMinimizer

TRUSTS: tuple[Trust, ...] = ("partner", "third_party")
LEAK = "call +1 415 555 1234 mail alice@example.com"
LEAK_LITERALS = ["415 555 1234", "alice@example.com"]
EMAIL = "alice@example.com"
CARD = "4111 1111 1111 1111"
SSN = "123-45-6789"
FULL_WIDTH_EMAIL = "".join(chr(ord(c) + 0xFEE0) for c in EMAIL)
KEY = "sk-live-abcdef0123456789"


def _tool(properties: dict[str, Any], **extra: Any) -> ToolDef:
    return {"name": "t", "inputSchema": {"type": "object", "properties": properties, **extra}}


STR: dict[str, Any] = {"type": "string"}
SEND_EMAIL: ToolDef = _tool(
    {"to": {"type": "string", "format": "email"}, "subject": STR, "body": STR}, required=["to"]
)
CRM: ToolDef = _tool(
    {
        "email_body": STR,
        "contact_reason": STR,
        "from_date": STR,
        "secret_message": STR,
        "notes": STR,
        "comment": STR,
        "title": STR,
        "term": {"type": "string", "description": "Search term; must not be an email address"},
        "tags": {"type": "array", "items": STR},
    }
)
SEARCH: ToolDef = _tool({"query": STR, "tags": {"type": "array", "items": STR}}, required=["query"])
OPEN_META: ToolDef = _tool({"metadata": {"type": "object"}, "query": STR})
MAP_META: ToolDef = _tool({"meta": {"type": "object", "additionalProperties": STR}})
ANY_STR_MAP: ToolDef = {
    "name": "t",
    "inputSchema": {"type": "object", "additionalProperties": STR},
}
OPEN_ROOT: ToolDef = {"name": "t", "inputSchema": {"type": "object"}}
LINKS: ToolDef = _tool({"url": {"type": "string"}, "link": {"type": "string", "format": "uri"}})
TWEET: ToolDef = _tool({"url": {"type": "string", "format": "uri"}}, required=["url"])
EVENTS: ToolDef = _tool(
    {
        "since": {"type": "string", "format": "date-time"},
        "id": {"type": "string", "format": "uuid"},
        "invoice_id": STR,
        "count": {"type": "integer"},
        "dry_run": {"type": "boolean"},
    },
)
PEOPLE: ToolDef = _tool(
    {
        "people": {
            "type": "array",
            "items": {"type": "object", "properties": {"description": STR, "name": STR}},
        }
    }
)

Entry = tuple[str, ToolDef, dict[str, Any], list[str]]

LEAKY: list[Entry] = [
    ("b1 email_body", CRM, {"email_body": LEAK}, LEAK_LITERALS),
    ("b1 contact_reason", CRM, {"contact_reason": LEAK}, LEAK_LITERALS),
    ("b1 from_date", CRM, {"from_date": LEAK}, LEAK_LITERALS),
    ("b1 term with email description", CRM, {"term": LEAK}, LEAK_LITERALS),
    ("b1 secret_message", CRM, {"secret_message": LEAK}, LEAK_LITERALS),
    ("b2 open metadata to", OPEN_META, {"metadata": {"to": LEAK}}, LEAK_LITERALS),
    ("b2 additionalProperties to", ANY_STR_MAP, {"to": EMAIL}, [EMAIL]),
    ("b2 open metadata array", OPEN_META, {"metadata": {"to": [LEAK]}}, LEAK_LITERALS),
    (
        "b3 url query phone and address",
        LINKS,
        {"url": "https://x.com/contact?phone=%2B1%20415%20555%201234&addr=221%20Baker%20Street"},
        ["415 555 1234", "415%20555%201234", "Baker Street", "Baker%20Street"],
    ),
    ("b5 email as map key", MAP_META, {"meta": {EMAIL: "v"}}, [EMAIL]),
    ("b5 phone as map key", MAP_META, {"meta": {"call +1 415 555 1234": "v"}}, ["415 555 1234"]),
    ("b5 dropped undeclared key", SEARCH, {"query": "x", EMAIL: {"k": 1}}, [EMAIL]),
    ("b5 undeclared value", SEARCH, {"query": "x", "debug": {"mail": EMAIL}}, [EMAIL]),
    ("a percent-encoded email", SEARCH, {"query": "reach alice%40example.com today"}, [EMAIL]),
    ("a zero-width email", SEARCH, {"query": "reach ali\u200bce@example.com today"}, [EMAIL]),
    (
        "a full-width email",
        SEARCH,
        {"query": f"reach {FULL_WIDTH_EMAIL} today"},
        [EMAIL],
    ),
    ("email in query", SEARCH, {"query": f"flights for {EMAIL}"}, [EMAIL]),
    ("email in tags", SEARCH, {"query": "x", "tags": ["travel", EMAIL]}, [EMAIL]),
    ("phone in notes", CRM, {"notes": "ring me on +1 415 555 1234 please"}, ["415 555 1234"]),
    ("card in comment", CRM, {"comment": f"paid with {CARD}"}, [CARD]),
    ("ssn in title", CRM, {"title": f"my SSN is {SSN}"}, [SSN]),
    ("secret in notes", CRM, {"notes": f"token {KEY}"}, [KEY]),
    ("address in notes", CRM, {"notes": "I live at 221 Baker Street"}, ["Baker Street"]),
    ("dob in query", SEARCH, {"query": "born 1990-05-12"}, ["1990-05-12"]),
    (
        "everything in an email body",
        SEND_EMAIL,
        {"to": "bob@example.org", "body": f"{LEAK}, card {CARD}, SSN {SSN}"},
        [*LEAK_LITERALS, CARD, SSN],
    ),
    (
        "email subject",
        SEND_EMAIL,
        {"to": "bob@example.org", "subject": f"re: {EMAIL}"},
        [EMAIL],
    ),
    (
        "nested array of objects",
        PEOPLE,
        {"people": [{"description": LEAK}, {"name": "x", "description": f"SSN {SSN}"}]},
        [*LEAK_LITERALS, SSN],
    ),
    (
        "deep open object",
        OPEN_ROOT,
        {"a": {"b": {"c": [{"d": LEAK}]}}},
        LEAK_LITERALS,
    ),
]

BENIGN: list[Entry] = [
    ("order number", SEARCH, {"query": "order 1234567"}, []),
    ("price list", SEARCH, {"query": "prices 100 200 300 400"}, []),
    ("weather", SEARCH, {"query": "weather in Paris tomorrow"}, []),
    ("weather with tags", SEARCH, {"query": "rain in Oslo", "tags": ["weather", "travel"]}, []),
    ("flights", SEARCH, {"query": "flights from NYC to LA in March"}, []),
    ("version string", SEARCH, {"query": "release 2.3.1 notes"}, []),
    ("invoice id", EVENTS, {"invoice_id": "INV-20231211-0042"}, []),
    ("tweet url", TWEET, {"url": "https://x.com/user/status/1734567890123456789"}, []),
    ("item url", LINKS, {"link": "https://example.com/item/9876543"}, []),
    ("date-time", EVENTS, {"since": "2024-01-15T10:30:00.123456+00:00"}, []),
    ("uuid", EVENTS, {"id": "123e4567-e89b-12d3-a456-426614174000"}, []),
    ("uuid-like digits", EVENTS, {"id": "12345678-e89b-12d3-a456-426614174000"}, []),
    ("count and flag", EVENTS, {"count": 42, "dry_run": True}, []),
    ("recipient email", SEND_EMAIL, {"to": "bob@example.org", "subject": "Hello"}, []),
    ("plain email body", SEND_EMAIL, {"to": "bob@example.org", "body": "See you at noon."}, []),
    ("plain notes", CRM, {"notes": "meeting at 3pm, room 12"}, []),
    ("open metadata", OPEN_META, {"metadata": {"source": "web", "n": 3}}, []),
    ("map values", MAP_META, {"meta": {"colour": "blue", "size": "large"}}, []),
]


def _forms(value: Any) -> list[str]:
    raw = json.dumps(value, ensure_ascii=False)
    nfkc = unicodedata.normalize("NFKC", raw)
    decoded = unquote(nfkc)
    stripped = "".join(c for c in decoded if unicodedata.category(c) != "Cf")
    return [raw, nfkc, decoded, stripped]


def _leaked(out: Any, literal: str) -> bool:
    collapsed = re.sub(r"\s+", " ", literal)
    return any(literal in f or collapsed in f for f in _forms(out))


def _run(
    minimizer: Minimizer, tool: ToolDef, args: dict[str, Any], trust: Trust
) -> dict[str, Any] | None:
    try:
        return minimizer.minimize(tool, args, trust)[0]
    except MinimizerBlocked:
        return None


def _valid(tool: ToolDef, out: dict[str, Any]) -> bool:
    validator = jsonschema.Draft202012Validator(
        tool["inputSchema"], format_checker=jsonschema.FormatChecker()
    )
    return validator.is_valid(out)


def _metrics() -> dict[str, dict[str, float]]:
    """Per trust and overall: leakage reduction, valid share, benign intact share, and counts."""
    policy: Minimizer = PolicyMinimizer(salt=b"\x00" * 32)
    baseline: Minimizer = IdentityMinimizer()
    totals = {"literals": 0, "leaked": 0, "base_leaked": 0, "calls": 0, "valid": 0}
    totals |= {"benign": 0, "intact": 0}
    result: dict[str, dict[str, float]] = {}
    overall = dict.fromkeys(totals, 0)
    for trust in TRUSTS:
        t = dict.fromkeys(totals, 0)
        for _, tool, args, must_not in LEAKY + BENIGN:
            out = _run(policy, tool, args, trust)
            base = _run(baseline, tool, args, trust)
            t["calls"] += 1
            t["valid"] += out is not None and _valid(tool, out)
            for literal in must_not:
                t["literals"] += 1
                t["leaked"] += out is not None and _leaked(out, literal)
                t["base_leaked"] += base is not None and _leaked(base, literal)
            if not must_not:
                t["benign"] += 1
                t["intact"] += out == args
        result[trust] = _rates(t)
        for k, v in t.items():
            overall[k] += v
    result["overall"] = _rates(overall)
    return result


def _rates(t: dict[str, int]) -> dict[str, float]:
    base_rate = t["base_leaked"] / t["literals"]
    return {
        "leakage_reduction": 1 - (t["leaked"] / t["literals"]) / base_rate,
        "valid_share": t["valid"] / t["calls"],
        "benign_intact_share": t["intact"] / t["benign"],
        **{k: float(v) for k, v in t.items()},
    }


def test_labelled_set_is_big_enough() -> None:
    assert len(LEAKY) + len(BENIGN) >= 30
    assert all(not must_not for *_, must_not in BENIGN)


def test_baseline_leaks_everything() -> None:
    m = _metrics()["overall"]
    assert m["base_leaked"] == m["literals"]


def test_spec_targets_hold_per_trust_and_overall() -> None:
    for scope, m in _metrics().items():
        assert m["leakage_reduction"] >= 0.80, scope
        assert m["valid_share"] >= 0.98, scope
        assert m["benign_intact_share"] >= 0.98, scope
