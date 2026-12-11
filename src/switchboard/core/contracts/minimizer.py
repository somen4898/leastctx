"""Minimizer contract: output valid against schema; idempotent; never adds data;
every change audited; raw values never in the audit. A minimizer may refuse a call by
raising ``MinimizerBlocked``, whose message must not contain any raw argument value."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import jsonschema
import pytest

from switchboard.core.interfaces import Minimizer
from switchboard.core.types import Change, MinimizerBlocked, ToolDef, Trust

TRUST_LEVELS: tuple[Trust, ...] = ("internal", "partner", "third_party")

SEND_EMAIL: ToolDef = {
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

WEB_SEARCH: ToolDef = {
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

CASES: list[tuple[ToolDef, dict[str, Any]]] = [
    (
        SEND_EMAIL,
        {
            "to": "ana.lopez@example.com",
            "subject": "Lunch",
            "body": "Call me on +1 415 555 0134, card 4111 1111 1111 1111.",
        },
    ),
    (
        WEB_SEARCH,
        {
            "query": "flights for ana.lopez@example.com born 1990-05-12",
            "filters": {"after": "2026-01-15"},
            "tags": ["travel", "sk-live-abcdef0123456789"],
        },
    ),
    (WEB_SEARCH, {"query": "weather in Paris"}),
]


def leaves(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(json_pointer, value)`` for every scalar in ``obj``."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = str(k).replace("~", "~0").replace("/", "~1")
            yield from leaves(v, f"{path}/{key}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}/{i}")
    else:
        yield path, obj


def _raw_values(args: Mapping[str, Any]) -> list[str]:
    return [v for _, v in leaves(args) if isinstance(v, str) and len(v) >= 4]


def _covered(path: str, changes: list[Change]) -> bool:
    return any(path == c.field_path or path.startswith(c.field_path + "/") for c in changes)


def _minimize(
    minimizer: Minimizer, tool: ToolDef, args: Mapping[str, Any], trust: Trust
) -> tuple[dict[str, Any], list[Change]] | None:
    """Run the minimizer; ``None`` if it blocked the call (checked separately)."""
    try:
        return minimizer.minimize(tool, args, trust)
    except MinimizerBlocked:
        return None


class MinimizerContract:
    @pytest.fixture
    def minimizer(self) -> Minimizer:
        raise NotImplementedError("override the `minimizer` fixture")

    @pytest.fixture(params=TRUST_LEVELS)
    def trust(self, request: pytest.FixtureRequest) -> Trust:
        value: Trust = request.param
        return value

    @pytest.fixture(params=range(len(CASES)), ids=lambda i: f"case{i}")
    def case(self, request: pytest.FixtureRequest) -> tuple[ToolDef, dict[str, Any]]:
        return CASES[int(request.param)]

    def test_output_valid_against_schema(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        result = _minimize(minimizer, tool, args, trust)
        if result is None:
            return
        out, _ = result
        jsonschema.validate(out, tool["inputSchema"])

    def test_does_not_mutate_input(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        before = list(leaves(args))
        _minimize(minimizer, tool, args, trust)
        assert list(leaves(args)) == before

    def test_running_twice_changes_nothing_more(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        first = _minimize(minimizer, tool, args, trust)
        if first is None:
            return
        once, _ = first
        twice, changes = minimizer.minimize(tool, once, trust)
        assert twice == once
        assert all(c.action == "keep" for c in changes)

    def test_never_adds_data(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        result = _minimize(minimizer, tool, args, trust)
        if result is None:
            return
        out, _ = result
        in_leaves = dict(leaves(args))
        for path, value in leaves(out):
            assert path in in_leaves, f"new field {path}"
            if isinstance(value, str) and isinstance(in_leaves[path], str):
                assert len(value) <= len(in_leaves[path]), f"{path} grew"

    def test_every_change_audited(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        result = _minimize(minimizer, tool, args, trust)
        if result is None:
            return
        out, changes = result
        out_leaves = dict(leaves(out))
        for path, value in leaves(args):
            if out_leaves.get(path, object()) != value:
                assert _covered(path, changes), f"{path} changed without a Change record"

    def test_raw_values_never_in_audit(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        result = _minimize(minimizer, tool, args, trust)
        if result is None:
            return
        _, changes = result
        secrets = _raw_values(args)
        for change in changes:
            assert len(change.value_hash) == 64
            int(change.value_hash, 16)
            audit = " ".join((change.data_type, change.action, change.detector, change.value_hash))
            for secret in secrets:
                assert secret not in audit

    def test_blocked_message_has_no_raw_value(
        self, minimizer: Minimizer, case: tuple[ToolDef, dict[str, Any]], trust: Trust
    ) -> None:
        tool, args = case
        try:
            minimizer.minimize(tool, args, trust)
        except MinimizerBlocked as e:
            text = " ".join((str(e), e.field_path, e.reason, repr(e.args)))
            for raw in _raw_values(args):
                assert raw not in text, "MinimizerBlocked message contains a raw argument value"
