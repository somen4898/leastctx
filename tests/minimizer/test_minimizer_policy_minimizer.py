from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from leastctx.config import LeastctxConfig, load_minimizer
from leastctx.core import Change, MinimizerBlocked, ToolDef, Trust, value_hash
from leastctx.core.contracts import MinimizerContract
from leastctx.core.contracts.minimizer import SEND_EMAIL, WEB_SEARCH
from leastctx.core.interfaces import Minimizer
from leastctx.minimizer import Policy, PolicyError, PolicyMinimizer, Rule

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
    token = value_hash("debug", SALT)[:12]
    assert ch == [Change("", "undeclared", "remove", f"schema:key#{token}", ch[0].value_hash)]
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
        ("/filters", "undeclared"),
        ("/people/0", "undeclared"),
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
    assert [c.field_path for c in ch] == ["", "", ""]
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
    cfg = LeastctxConfig.model_validate({"minimizer": {"policy": str(custom)}})
    out, ch = PolicyMinimizer(cfg, salt=SALT).minimize(
        WEB_SEARCH, {"query": "ana@example.com"}, "third_party"
    )
    assert out["query"] == "ana@example.com"
    assert ch == []


def test_bad_config_policy_raises(tmp_path: Path) -> None:
    cfg = LeastctxConfig.model_validate({"minimizer": {"policy": str(tmp_path / "nope.yaml")}})
    with pytest.raises(PolicyError):
        PolicyMinimizer(cfg, salt=SALT)


def test_no_files_written_without_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEASTCTX_CONFIG_DIR", str(tmp_path))
    out, ch = PolicyMinimizer().minimize(WEB_SEARCH, {"query": "weather in Paris"}, "third_party")
    assert (out, ch) == ({"query": "weather in Paris"}, [])
    assert list(tmp_path.iterdir()) == []


def test_zero_arg_construction_uses_config_dir_salt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEASTCTX_CONFIG_DIR", str(tmp_path))
    m = PolicyMinimizer()
    _, ch = m.minimize(WEB_SEARCH, {"query": "ana@example.com"}, "third_party")
    assert (tmp_path / "salt").exists()
    assert ch[0].value_hash == value_hash("ana@example.com", (tmp_path / "salt").read_bytes())


def test_satisfies_protocol() -> None:
    assert isinstance(PolicyMinimizer(salt=SALT), Minimizer)


def test_loadable_via_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEASTCTX_CONFIG_DIR", str(tmp_path))
    assert isinstance(load_minimizer("policy"), PolicyMinimizer)
    custom = tmp_path / "keep.yaml"
    custom.write_text(
        "rules:\n  - {trust: '*', data_type: '*', field_purpose: '*', action: keep}\n"
    )
    cfg = LeastctxConfig.model_validate({"minimizer": {"policy": str(custom)}})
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


def _valid(out: dict[str, Any], t: ToolDef) -> None:
    jsonschema.validate(out, t["inputSchema"])


SSN_AND_EMAIL = "My SSN is 123-45-6789, email ana@example.com"


@pytest.mark.parametrize("name", ["text_to_translate", "email_body", "contact_message"])
def test_pii_inside_a_named_text_field_is_scanned(name: str) -> None:
    out, ch = make().minimize(
        tool({name: {"type": "string"}}), {name: SSN_AND_EMAIL}, "third_party"
    )
    assert "123-45-6789" not in out[name]
    assert ("us_ssn", "remove") in [(c.data_type, c.action) for c in ch]
    assert "ana@example.com" not in out[name]


def test_url_field_with_embedded_secret_is_scanned() -> None:
    url = "https://x.com/reset?email=ana@example.com&key=sk-live-abcdef0123456789"
    out, _ = make().minimize(tool({"url": {"type": "string"}}), {"url": url}, "third_party")
    assert "sk-live" not in out["url"]


def test_recipient_with_display_name_keeps_the_email() -> None:
    args = {"to": "Ana <ana@example.com>"}
    out, ch = make().minimize(tool({"to": {"type": "string"}}), args, "third_party")
    assert (out, ch) == (args, [])


def test_credential_field_still_scans_for_other_pii() -> None:
    t = tool({"secret_message": {"type": "string"}})
    out, _ = make().minimize(t, {"secret_message": "ssn 123-45-6789"}, "third_party")
    assert "123-45-6789" not in out["secret_message"]


def test_unsure_whole_value_keep_is_logged_once() -> None:
    t = tool({"email_address": {"type": "string"}})
    policy = Policy(unsure={"internal": "keep"}, rules=())
    _, ch = PolicyMinimizer(policy=policy, salt=SALT).minimize(
        t, {"email_address": "ana@example.com"}, "internal"
    )
    assert [(c.data_type, c.action) for c in ch] == [("email", "keep")]


def test_minlength_violation_after_edit_drops_the_field() -> None:
    t = tool({"query": {"type": "string", "minLength": 1}})
    out, _ = make().minimize(t, {"query": "ana@example.com"}, "third_party")
    assert out == {}
    _valid(out, t)
    required = tool({"query": {"type": "string", "minLength": 1}}, required=["query"])
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(required, {"query": "ana@example.com"}, "third_party")
    assert e.value.reason == "required field would be removed"


def test_pattern_violation_after_edit_drops_the_field() -> None:
    t = tool({"query": {"type": "string", "pattern": "^[a-z ]+@"}})
    out, _ = make().minimize(t, {"query": "x ana@example.com"}, "third_party")
    assert out == {}
    bad = tool({"query": {"type": "string", "pattern": "("}})
    assert make().minimize(bad, {"query": "x ana@example.com"}, "third_party")[0] == {}


def test_minlength_violation_after_whole_value_transform_drops_the_field() -> None:
    t = tool({"dob": {"type": "string", "minLength": 10}})
    out, ch = make().minimize(t, {"dob": "1990-05-12"}, "partner")
    assert out == {}
    assert [c.action for c in ch] == ["remove"]


def test_unique_items_duplicates_after_edit_are_dropped() -> None:
    t = tool({"tags": {"type": "array", "uniqueItems": True, "items": {"type": "string"}}})
    out, _ = make().minimize(t, {"tags": ["ana@example.com", "bob@example.com"]}, "partner")
    assert out == {"tags": ["example.com"]}
    _valid(out, t)
    floor = tool(
        {"tags": {"type": "array", "uniqueItems": True, "minItems": 2, "items": {"type": "string"}}}
    )
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(floor, {"tags": ["ana@example.com", "bob@example.com"]}, "partner")
    assert e.value.reason == "array would go below minItems"


def test_boolean_and_count_fields_with_sensitive_names_pass_through() -> None:
    t = tool(
        {
            "email_verified": {"type": "boolean"},
            "email_count": {"type": "integer"},
            "ip_version": {"type": "integer"},
            "phone_count": {"type": "number"},
        },
        required=["email_verified"],
    )
    args = {"email_verified": True, "email_count": 3, "ip_version": 4, "phone_count": 2.5}
    out, ch = make().minimize(t, args, "third_party")
    assert (out, ch) == (args, [])


def test_number_with_a_plausible_shape_keeps_its_hint() -> None:
    t = tool({"phone": {"type": "integer"}, "card_number": {"type": "integer"}})
    out, _ = make().minimize(
        t, {"phone": 14155550134, "card_number": 4111111111111111}, "third_party"
    )
    assert out == {}


def test_card_shaped_integer_without_a_name_hint_is_removed() -> None:
    t = tool({"value": {"type": "integer"}})
    out, ch = make().minimize(t, {"value": 4111111111111111}, "third_party")
    assert out == {}
    assert [(c.data_type, c.action) for c in ch] == [("credit_card", "remove")]


EMAIL_KEY = "ana.lopez@example.com"


def _no_key(changes: list[Change]) -> None:
    assert not any("ana" in c.field_path for c in changes)


def test_sensitive_map_key_is_dropped_with_parent_path() -> None:
    t = tool(
        {
            "people": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {"ssn": {"type": "string"}},
                    "required": ["ssn"],
                },
            }
        }
    )
    out, ch = make().minimize(t, {"people": {EMAIL_KEY: {"ssn": "123-45-6789"}}}, "third_party")
    assert out == {"people": {}}
    assert [(c.field_path, c.data_type, c.action, c.detector) for c in ch] == [
        ("/people", "email", "remove", "regex:email")
    ]
    assert ch[0].value_hash == value_hash(EMAIL_KEY, SALT)


def test_sensitive_map_key_kept_reports_under_parent_path() -> None:
    t = tool(
        {
            "people": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {"ssn": {"type": "string"}},
                    "required": ["ssn"],
                },
            }
        }
    )
    policy = Policy(
        rules=(
            Rule(trust="*", data_type="email", field_purpose="other", action="keep"),
            Rule(trust="*", data_type="us_ssn", field_purpose="*", action="remove"),
        )
    )
    m = PolicyMinimizer(policy=policy, salt=SALT)
    with pytest.raises(MinimizerBlocked) as e:
        m.minimize(t, {"people": {EMAIL_KEY: {"ssn": "123-45-6789"}}}, "third_party")
    assert e.value.field_path == "/people/ssn"
    assert "ana" not in str(e.value)


def test_sensitive_map_key_unsure_keep_is_logged_at_parent() -> None:
    t = tool({"meta": {"type": "object", "additionalProperties": {"type": "string"}}})
    out, ch = make().minimize(t, {"meta": {EMAIL_KEY: "v"}}, "internal")
    assert out == {"meta": {EMAIL_KEY: "v"}}
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [("/meta", "email", "keep")]


def test_required_sensitive_key_blocks_with_parent_path() -> None:
    t = tool(
        {
            "meta": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "required": [EMAIL_KEY],
            }
        }
    )
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(t, {"meta": {EMAIL_KEY: "v"}}, "third_party")
    assert e.value.field_path == "/meta"
    assert e.value.reason == "required field would be removed"
    assert "ana" not in str(e.value)


def test_undeclared_sensitive_key_is_audited_under_parent_path() -> None:
    t = tool({"meta": {"type": "object", "properties": {}, "additionalProperties": False}})
    out, ch = make().minimize(t, {"meta": {EMAIL_KEY: 1}}, "third_party")
    assert out == {"meta": {}}
    assert [(c.field_path, c.data_type) for c in ch] == [("/meta", "undeclared")]
    _no_key(ch)


def test_declared_property_name_is_never_scanned_as_a_key() -> None:
    t = tool({EMAIL_KEY: {"type": "string"}})
    out, ch = make().minimize(t, {EMAIL_KEY: "v"}, "third_party")
    assert (out, ch) == ({EMAIL_KEY: "v"}, [])


def test_pass_cap_falls_back_to_removal_and_stays_idempotent() -> None:
    args = {"body": "a@b@c@d@e@f@example.com"}
    t = tool({"body": {"type": "string"}})
    m = make()
    once, _ = m.minimize(t, args, "partner")
    twice, changes = m.minimize(t, once, "partner")
    assert twice == once
    assert all(c.action == "keep" for c in changes)


def test_uuid_identifier_survives_the_span_scan() -> None:
    uid = "123e4567-e89b-12d3-a456-426614174000"
    t = tool({"id": {"type": "string", "format": "uuid"}, "request_id": {"type": "string"}})
    args = {"id": uid, "request_id": uid}
    assert make().minimize(t, args, "third_party") == (args, [])


@pytest.mark.parametrize(
    "name,fmt,value",
    [
        ("url", "uri", "https://x.com/user/status/1734567890123456789"),
        ("since", "date-time", "2024-01-15T10:30:00.123456+00:00"),
        ("invoice_id", None, "INV-20231211-0042"),
        ("id", "uuid", "12345678-e89b-12d3-a456-426614174000"),
        ("link", None, "https://example.com/item/9876543"),
    ],
)
def test_digits_in_ids_urls_and_dates_pass_unchanged(
    name: str, fmt: str | None, value: str
) -> None:
    schema: dict[str, Any] = {"type": "string", **({"format": fmt} if fmt else {})}
    t = tool({name: schema}, required=[name])
    assert make().minimize(t, {name: value}, "third_party") == ({name: value}, [])


def test_url_field_still_loses_secret_and_email() -> None:
    url = "https://x.com/reset?email=ana@example.com&key=sk-live-abcdef0123456789"
    out, _ = make().minimize(tool({"url": {"type": "string"}}), {"url": url}, "third_party")
    assert "sk-live" not in out["url"]
    assert "ana@" not in out["url"]


def test_every_detection_in_a_sensitive_key_is_decided() -> None:
    t = tool({"m": {"type": "object", "additionalProperties": {"type": "string"}}})
    key = "10.0.0.1 sk-live-abcdef0123456789"
    out, ch = make().minimize(t, {"m": {key: "v"}}, "internal")
    assert out == {"m": {}}
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [("/m", "secret", "remove")]
    assert "sk-live" not in str(ch)


def test_unique_items_drop_is_audited_at_its_own_index() -> None:
    t = tool({"tags": {"type": "array", "uniqueItems": True, "items": {"type": "string"}}})
    out, ch = make().minimize(t, {"tags": ["ana@example.com", "example.com"]}, "partner")
    assert out == {"tags": ["example.com"]}
    assert [(c.field_path, c.data_type, c.action) for c in ch] == [
        ("/tags/0", "email", "generalize"),
        ("/tags/1", "email", "remove"),
    ]
    assert ch[1].detector == "schema:uniqueItems"
    assert ch[1].value_hash == value_hash('"example.com"', SALT)


def test_huge_integer_passes_through() -> None:
    t = tool({"value": {"type": "integer"}, "phone": {"type": "integer"}})
    args = {"value": 10**5000, "phone": 10**30}
    assert make().minimize(t, args, "third_party") == (args, [])


LEAK = "call +1 415 555 1234 mail alice@example.com"


def _leaks(out: Any) -> bool:
    text = str(out)
    return "555 1234" in text or "alice@example.com" in text


@pytest.mark.parametrize("name", ["email_body", "contact_reason", "from_date"])
def test_free_text_name_wins_over_contact_and_date_tokens(name: str) -> None:
    out, _ = make().minimize(tool({name: {"type": "string"}}), {name: LEAK}, "third_party")
    assert not _leaks(out)


def test_description_mentioning_email_address_does_not_exempt_a_free_text_field() -> None:
    t = tool(
        {"term": {"type": "string", "description": "Search term; must not be an email address"}}
    )
    out, _ = make().minimize(t, {"term": LEAK}, "third_party")
    assert not _leaks(out)


def test_url_field_loses_phone_and_address_in_its_query() -> None:
    url = "https://x.com/contact?phone=%2B1%20415%20555%201234&addr=221%20Baker%20Street"
    out, _ = make().minimize(tool({"url": {"type": "string"}}), {"url": url}, "third_party")
    assert "415" not in out["url"]
    assert "Baker" not in out["url"]


def test_open_object_property_gets_no_name_based_purpose() -> None:
    t = tool({"metadata": {"type": "object"}})
    out, _ = make().minimize(t, {"metadata": {"to": LEAK}}, "third_party")
    assert not _leaks(out)


def test_additional_properties_key_named_to_is_free_text() -> None:
    t = {"name": "t", "inputSchema": {"type": "object", "additionalProperties": {"type": "string"}}}
    out, ch = make().minimize(t, {"to": "alice@example.com"}, "third_party")
    assert out == {"to": ""}
    assert [(c.data_type, c.action) for c in ch] == [("email", "remove")]


def test_pattern_properties_key_gets_no_name_based_purpose() -> None:
    t = tool({}, patternProperties={"^x": {"type": "string"}}, additionalProperties=False)
    out, _ = make().minimize(t, {"x_to": LEAK}, "third_party")
    assert not _leaks(out)


def test_array_items_under_an_open_key_inherit_the_free_text_status() -> None:
    t = tool({"metadata": {"type": "object"}})
    out, _ = make().minimize(t, {"metadata": {"to": [LEAK]}}, "third_party")
    assert not _leaks(out)


def _nest(levels: int, leaf: Any, key: str | None = "a") -> Any:
    """``levels`` containers deep, the outermost being the args object (key set) or a list."""
    value = leaf
    for _ in range(levels):
        value = {key: value} if key is not None else [value]
    return value


_OPEN = {"name": "t", "inputSchema": {"type": "object"}}


def test_nesting_beyond_64_levels_is_blocked() -> None:
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(_OPEN, _nest(65, "x"), "third_party")
    assert e.value.reason == "nesting too deep"


def test_nesting_of_64_levels_passes() -> None:
    args = _nest(64, "x")
    out, _ = make().minimize(_OPEN, args, "third_party")
    assert out == args


def test_very_deep_list_is_blocked_not_a_recursion_error() -> None:
    args = {"a": _nest(5000, "x", key=None)}
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(_OPEN, args, "third_party")
    assert e.value.reason == "nesting too deep"


def test_very_deep_dropped_value_is_blocked_not_a_recursion_error() -> None:
    t = tool({}, additionalProperties=False)
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(t, {"junk": _nest(100_000, "x", key=None)}, "third_party")
    assert e.value.reason == "nesting too deep"


def test_dropped_value_beyond_64_levels_is_blocked() -> None:
    t = tool({}, additionalProperties=False)
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(t, {"junk": _nest(64, "x", key=None)}, "third_party")
    assert e.value.reason == "nesting too deep"


def test_dropped_value_of_64_levels_is_dropped() -> None:
    t = tool({}, additionalProperties=False)
    out, changes = make().minimize(t, {"junk": _nest(63, "x", key=None)}, "third_party")
    assert out == {}
    assert [c.action for c in changes] == ["remove"]


def test_dropped_undeclared_key_is_audited_at_parent_with_hashed_key_token() -> None:
    t = tool({"filters": {"type": "object", "properties": {}, "additionalProperties": False}})
    out, ch = make().minimize(t, {"filters": {"ana@example.com": {"k": 1}}, "top": 2}, "partner")
    assert out == {"filters": {}}
    assert ch == [
        Change(
            "/filters",
            "undeclared",
            "remove",
            f"schema:key#{value_hash('ana@example.com', SALT)[:12]}",
            value_hash('{"k": 1}', SALT),
        ),
        Change(
            "",
            "undeclared",
            "remove",
            f"schema:key#{value_hash('top', SALT)[:12]}",
            value_hash("2", SALT),
        ),
    ]


def test_key_text_never_reaches_path_or_detector_and_tokens_are_stable() -> None:
    t = tool(
        {
            "meta": {"type": "object", "additionalProperties": {"type": "string"}},
            "strict": {"type": "object", "properties": {}, "additionalProperties": False},
        }
    )
    args = {"meta": {"x/y": "v"}, "strict": {"ana@example.com": "v"}}
    runs = [make().minimize(t, args, "third_party") for _ in range(2)]
    for out, ch in runs:
        assert out == {"meta": {"x/y": "v"}, "strict": {}}
        for c in ch:
            assert "x/y" not in c.field_path + c.detector
            assert "ana" not in c.field_path + c.detector
            assert c.field_path in ("/meta", "/strict")
    assert runs[0][1] == runs[1][1]
    assert runs[0][1][0].detector.startswith("schema:key#")


def test_deep_block_path_hides_open_keys() -> None:
    with pytest.raises(MinimizerBlocked) as e:
        make().minimize(_OPEN, _nest(65, "x", key="key-name"), "third_party")
    assert e.value.field_path == ""
