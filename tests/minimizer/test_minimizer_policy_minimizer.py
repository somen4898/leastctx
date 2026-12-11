from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from switchboard.config import SwitchboardConfig, load_minimizer
from switchboard.core import Change, MinimizerBlocked, ToolDef, Trust, value_hash
from switchboard.core.contracts import MinimizerContract
from switchboard.core.contracts.minimizer import SEND_EMAIL, WEB_SEARCH
from switchboard.core.interfaces import Minimizer
from switchboard.minimizer import Policy, PolicyError, PolicyMinimizer, Rule

SALT = b"\x00" * 32


def make() -> PolicyMinimizer:
    return PolicyMinimizer(salt=SALT)


def tool(properties: dict[str, Any], **extra: Any) -> ToolDef:
    return {"name": "t", "inputSchema": {"type": "object", "properties": properties, **extra}}


class TestPolicyMinimizerContract(MinimizerContract):
    @pytest.fixture
    def minimizer(self) -> Minimizer:
        return PolicyMinimizer(salt=SALT)


def test_design_example_send_email_keeps_recipient() -> None:
    out, changes = make().minimize(
        SEND_EMAIL, {"to": "ana@example.com", "subject": "Hi"}, "third_party"
    )
    assert out["to"] == "ana@example.com"
    assert changes == []


def test_design_example_search_removes_email() -> None:
    out, ch = make().minimize(WEB_SEARCH, {"query": "flights for ana@example.com"}, "third_party")
    assert out["query"] == "flights for "
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [("/query", "email", "remove")]


def test_dob_removed_third_party_generalized_partner() -> None:
    args = {"query": "born 1990-05-12"}
    assert make().minimize(WEB_SEARCH, args, "third_party")[0]["query"] == "born "
    out, ch = make().minimize(WEB_SEARCH, args, "partner")
    assert out["query"] == "born 1990"
    assert [(c.data_type, c.action) for c in ch] == [("date_of_birth", "generalize")]


def test_partner_email_generalized_to_domain() -> None:
    out, _ = make().minimize(WEB_SEARCH, {"query": "mail ana@example.com now"}, "partner")
    assert out["query"] == "mail example.com now"


def test_internal_unsure_keeps_and_logs() -> None:
    args = {"body": "I live at 221 Baker Street"}
    out, ch = make().minimize(SEND_EMAIL, {"to": "a@b.co", **args}, "internal")
    assert out["body"] == args["body"]
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [
        ("/body", "street_address", "keep")
    ]


def test_third_party_unsure_removes() -> None:
    out, ch = make().minimize(
        SEND_EMAIL, {"to": "a@b.co", "body": "I live at 221 Baker Street"}, "third_party"
    )
    assert "Baker" not in out["body"]
    assert [(c.data_type, c.action) for c in ch] == [("street_address", "remove")]


def test_undeclared_arg_dropped_and_audited() -> None:
    out, ch = make().minimize(WEB_SEARCH, {"query": "x", "debug": {"token": "abc"}}, "internal")
    assert "debug" not in out
    assert ch == [Change("/debug", "undeclared", "remove", "schema", ch[0].value_hash)]
    assert ch[0].value_hash == value_hash('{"token": "abc"}', SALT)


def test_nested_objects_and_arrays() -> None:
    t = tool(
        {
            "filters": {"type": "object", "properties": {"q": {"type": "string"}}},
            "people": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"email": {"type": "string", "format": "email"}},
                },
            },
        }
    )
    args: dict[str, Any] = {
        "filters": {"q": "a", "extra": 1},
        "people": [{"email": "a@b.co", "x": 1}, {"email": "c@d.co"}],
    }
    out, ch = make().minimize(t, args, "third_party")
    assert out == {"filters": {"q": "a"}, "people": [{"email": "a@b.co"}, {"email": "c@d.co"}]}
    assert [(c.field_path, c.data_type) for c in ch] == [
        ("/filters/extra", "undeclared"),
        ("/people/0/x", "undeclared"),
    ]
    assert args["people"] == [{"email": "a@b.co", "x": 1}, {"email": "c@d.co"}]


def test_secret_in_array_item() -> None:
    out, ch = make().minimize(
        WEB_SEARCH, {"query": "q", "tags": ["travel", "sk-live-abcdef0123456789"]}, "third_party"
    )
    assert out["tags"] == ["travel", ""]
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [("/tags/1", "secret", "remove")]


@pytest.mark.parametrize("schema", [None, {}])
def test_no_or_empty_input_schema(schema: dict[str, Any] | None) -> None:
    t: ToolDef = {"name": "t"} if schema is None else {"name": "t", "inputSchema": schema}
    out, ch = make().minimize(t, {"query": "hi ana@example.com", "n": 3}, "third_party")
    assert out == {"query": "hi ", "n": 3}
    assert [c.data_type for c in ch] == ["email"]


def test_structured_field_removed_when_optional() -> None:
    t = tool({"ssn": {"type": "string"}, "query": {"type": "string"}})
    out, ch = make().minimize(t, {"ssn": "123-45-6789", "query": "x"}, "third_party")
    assert out == {"query": "x"}
    assert [(c.field_path, c.data_type, c.action, c.detector) for c in ch] == [
        ("/ssn", "us_ssn", "remove", "field:name")
    ]


def test_required_field_removal_blocks() -> None:
    t = tool({"ssn": {"type": "string"}}, required=["ssn"])
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(t, {"ssn": "123-45-6789"}, "third_party")
    assert e.value.field_path == "/ssn"
    assert e.value.reason == "required field would be removed"
    assert "123-45-6789" not in str(e.value)


def test_required_integer_ssn_blocks() -> None:
    t = tool({"ssn": {"type": "integer"}}, required=["ssn"])
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(t, {"ssn": 123456789}, "third_party")
    assert e.value.field_path == "/ssn"
    out, ch = make().minimize(t, {"ssn": 123456789}, "internal")
    assert out == {"ssn": 123456789}
    assert [(c.data_type, c.action) for c in ch] == [("us_ssn", "keep")]


def test_min_items_blocks() -> None:
    def dob_tool(**extra: Any) -> ToolDef:
        return tool(
            {"dob": {"type": "array", "items": {"type": "string", "format": "date"}, **extra}}
        )

    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(dob_tool(minItems=1), {"dob": ["1990-05-12"]}, "third_party")
    assert e.value.field_path == "/dob/0"
    assert e.value.reason == "array would go below minItems"
    out, ch = make().minimize(dob_tool(), {"dob": ["1990-05-12"]}, "third_party")
    assert out == {"dob": []}
    assert [(c.field_path, c.action) for c in ch] == [("/dob/0", "remove")]


def test_removed_array_item_keeps_original_index_in_path() -> None:
    t = tool({"url": {"type": "array", "items": {"type": "string"}}})
    out, ch = make().minimize(t, {"url": ["x", "ana@example.com", "y"]}, "third_party")
    assert out == {"url": ["x", "y"]}
    assert [c.field_path for c in ch] == ["/url/1"]


def test_generalize_on_formatted_field_degrades_to_remove() -> None:
    t = tool({"dob": {"type": "string", "format": "date"}})
    out, ch = make().minimize(t, {"dob": "1990-05-12"}, "partner")
    assert out == {}
    assert [c.action for c in ch] == ["remove"]


def test_generalize_whole_value_on_plain_field() -> None:
    t = tool({"email_address": {"type": "string"}, "dob": {"type": "string"}})
    out, ch = make().minimize(t, {"dob": "1990-05-12"}, "partner")
    assert out == {"dob": "1990"}
    assert [c.action for c in ch] == ["generalize"]


def test_whole_value_generalize_is_idempotent() -> None:
    t = tool({"dob": {"type": "string"}})
    once, _ = make().minimize(t, {"dob": "1990-05-12"}, "partner")
    assert once == {"dob": "1990"}
    twice, changes = make().minimize(t, once, "partner")
    assert twice == once
    assert changes == []


def test_whole_value_truncate_is_idempotent() -> None:
    policy = Policy(
        rules=(Rule(trust="partner", data_type="phone", field_purpose="*", action="truncate"),)
    )
    m = PolicyMinimizer(policy=policy, salt=SALT)
    t = tool({"phone_number": {"type": "string"}})
    once, changes = m.minimize(t, {"phone_number": "+1 415 555 0134"}, "partner")
    assert once == {"phone_number": "0134"}
    assert [c.action for c in changes] == ["truncate"]
    twice, changes = m.minimize(t, once, "partner")
    assert twice == once
    assert changes == []


def test_free_text_edits_reach_a_fixed_point() -> None:
    args = {"query": "4111 1111 sk-live-abcdef0123456789 1111 1111"}
    m = make()
    once, _ = m.minimize(WEB_SEARCH, args, "partner")
    twice, changes = m.minimize(WEB_SEARCH, once, "partner")
    assert twice == once
    assert all(c.action == "keep" for c in changes)


def test_change_hash_is_value_hash() -> None:
    _, ch = make().minimize(WEB_SEARCH, {"query": "ana@example.com"}, "third_party")
    assert ch[0].value_hash == value_hash("ana@example.com", SALT)


def test_pointer_escaping_unicode_and_slash() -> None:
    t = tool({}, additionalProperties=True)
    args = {"a/b": "x@y.co", "x~y": "x@y.co", "名前": "x@y.co"}
    out, ch = make().minimize(t, args, "third_party")
    assert [c.field_path for c in ch] == ["/a~1b", "/x~0y", "/名前"]
    assert set(out) == set(args)


def test_pydantic_style_schema_keeps_declared_fields() -> None:
    schema = {
        "$defs": {
            "Filters": {
                "type": "object",
                "properties": {"lang": {"type": "string"}},
            },
            "A": {
                "type": "object",
                "properties": {"kind": {"const": "a"}, "x": {"type": "string"}},
            },
            "B": {
                "type": "object",
                "properties": {"kind": {"const": "b"}, "y": {"type": "string"}},
            },
        },
        "type": "object",
        "properties": {
            "filters": {"anyOf": [{"$ref": "#/$defs/Filters"}, {"type": "null"}]},
            "choice": {"anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]},
        },
    }
    t: ToolDef = {"name": "t", "inputSchema": schema}
    args = {"filters": {"lang": "en"}, "choice": {"kind": "b", "y": "v"}}
    out, ch = make().minimize(t, args, "third_party")
    assert out == args
    assert ch == []


def test_policy_from_config(tmp_path: Path) -> None:
    custom = tmp_path / "p.yaml"
    custom.write_text(
        "unsure: {internal: keep, partner: keep, third_party: keep}\n"
        "rules:\n  - {trust: '*', data_type: '*', field_purpose: '*', action: keep}\n"
    )
    cfg = SwitchboardConfig.model_validate({"minimizer": {"policy": str(custom)}})
    out, ch = PolicyMinimizer(cfg, salt=SALT).minimize(
        WEB_SEARCH, {"query": "ana@example.com"}, "third_party"
    )
    assert out["query"] == "ana@example.com"
    assert ch == []


def test_bad_config_policy_raises(tmp_path: Path) -> None:
    cfg = SwitchboardConfig.model_validate({"minimizer": {"policy": str(tmp_path / "nope.yaml")}})
    with pytest.raises(PolicyError):
        PolicyMinimizer(cfg, salt=SALT)


def test_no_files_written_without_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path))
    out, ch = PolicyMinimizer().minimize(WEB_SEARCH, {"query": "weather in Paris"}, "third_party")
    assert (out, ch) == ({"query": "weather in Paris"}, [])
    assert list(tmp_path.iterdir()) == []


def test_zero_arg_construction_uses_config_dir_salt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path))
    m = PolicyMinimizer()
    _, ch = m.minimize(WEB_SEARCH, {"query": "ana@example.com"}, "third_party")
    assert (tmp_path / "salt").exists()
    assert ch[0].value_hash == value_hash("ana@example.com", (tmp_path / "salt").read_bytes())


def test_satisfies_protocol() -> None:
    assert isinstance(PolicyMinimizer(salt=SALT), Minimizer)


def test_loadable_via_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path))
    assert isinstance(load_minimizer("policy"), PolicyMinimizer)
    custom = tmp_path / "keep.yaml"
    custom.write_text(
        "rules:\n  - {trust: '*', data_type: '*', field_purpose: '*', action: keep}\n"
    )
    cfg = SwitchboardConfig.model_validate({"minimizer": {"policy": str(custom)}})
    out, _ = load_minimizer("policy", cfg).minimize(
        WEB_SEARCH, {"query": "ana@example.com"}, "third_party"
    )
    assert out["query"] == "ana@example.com"


@pytest.mark.parametrize("trust", ["internal", "partner", "third_party"])
def test_typical_call_is_fast(trust: Trust) -> None:
    m = make()
    args = {
        "query": "flights for ana.lopez@example.com born 1990-05-12",
        "filters": {"after": "2026-01-15"},
        "tags": ["travel", "sk-live-abcdef0123456789"],
    }
    m.minimize(WEB_SEARCH, args, trust)
    start = time.perf_counter()
    for _ in range(50):
        m.minimize(WEB_SEARCH, args, trust)
    assert (time.perf_counter() - start) / 50 < 0.015
