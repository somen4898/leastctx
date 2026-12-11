from typing import Any

import jsonschema

from switchboard.minimizer.schema import (
    item_schema,
    json_type,
    object_keys,
    required_keys,
    resolve,
)

PYD: dict[str, Any] = {
    "type": "object",
    "$defs": {"Addr": {"type": "object", "properties": {"city": {"type": "string"}}}},
    "properties": {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "addr": {"$ref": "#/$defs/Addr"},
    },
}


def test_ref_and_nullable_anyof_fields_are_declared() -> None:
    assert resolve(PYD["properties"]["addr"], PYD, {})["properties"]["city"] == {"type": "string"}
    assert resolve(PYD["properties"]["note"], PYD, "x") == {"type": "string"}
    assert resolve(PYD["properties"]["note"], PYD, None) == {"type": "null"}


def test_union_object_branches_declare_keys() -> None:
    s: dict[str, Any] = {
        "anyOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"b": {"type": "integer"}},
                "additionalProperties": False,
            },
        ]
    }
    r = resolve(s, s, {"a": "x", "b": 1, "c": 2})
    assert object_keys(r, "a") == (True, {"type": "string"})
    assert object_keys(r, "b") == (True, {"type": "integer"})
    assert object_keys(r, "c")[0] is False


def test_oneof_with_ref_branches() -> None:
    root: dict[str, Any] = {
        "$defs": {
            "A": {"type": "object", "properties": {"a": {"type": "string"}}},
            "B": {"type": "object", "properties": {"b": {"type": "integer"}}},
        },
        "oneOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}],
    }
    r = resolve(root, root, {"a": "x"})
    assert object_keys(r, "a")[0] is True
    assert object_keys(r, "b")[0] is True
    assert object_keys(r, "c")[0] is False
    assert not {"$ref", "allOf", "anyOf", "oneOf"} & set(r)


def test_all_of_merges() -> None:
    s: dict[str, Any] = {
        "allOf": [
            {"properties": {"a": {}}, "required": ["a"]},
            {"properties": {"b": {}}, "required": ["b"]},
        ]
    }
    r = resolve(s, s, {})
    assert set(r["properties"]) == {"a", "b"} and required_keys(r) == {"a", "b"}


def test_bad_ref_is_open() -> None:
    assert resolve({"$ref": "#/nope"}, {}, 1) == {}


def test_ref_cycle_terminates() -> None:
    assert resolve({"$ref": "#"}, {"$ref": "#"}, {}) == {}
    root: dict[str, Any] = {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}
    assert resolve({"$ref": "#/$defs/A"}, root, {}) == {}


def test_ref_pointer_unescapes_and_definitions() -> None:
    root: dict[str, Any] = {
        "definitions": {"a/b": {"type": "string"}, "c~d": {"type": "integer"}},
    }
    assert resolve({"$ref": "#/definitions/a~1b"}, root, "x") == {"type": "string"}
    assert resolve({"$ref": "#/definitions/c~0d"}, root, 1) == {"type": "integer"}


def test_ref_keeps_sibling_keywords_base_wins() -> None:
    root: dict[str, Any] = {"$defs": {"S": {"type": "string", "minLength": 1}}}
    r = resolve({"$ref": "#/$defs/S", "description": "d", "minLength": 3}, root, "x")
    assert r == {"type": "string", "minLength": 3, "description": "d"}


def test_depth_over_limit_is_open() -> None:
    root: dict[str, Any] = {"$defs": {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(30)}}
    root["$defs"]["d30"] = {"type": "string"}
    assert resolve({"$ref": "#/$defs/d0"}, root, "x") == {}


def test_nonobject_branches_skipped_for_dict_value() -> None:
    s: dict[str, Any] = {"anyOf": [{"type": "string"}, {"type": "object", "properties": {"a": {}}}]}
    r = resolve(s, s, {"a": 1})
    assert object_keys(r, "a")[0] is True
    assert object_keys(r, "b")[0] is False


def test_open_branch_keeps_everything_declared() -> None:
    s: dict[str, Any] = {"anyOf": [{"type": "object", "properties": {"a": {}}}, {"type": "object"}]}
    r = resolve(s, s, {"z": 1})
    assert object_keys(r, "z")[0] is True


def test_dict_additional_properties_from_single_branch() -> None:
    s: dict[str, Any] = {
        "anyOf": [
            {"properties": {"a": {}}, "additionalProperties": {"type": "string"}},
            {"properties": {"b": {}}, "additionalProperties": False},
        ]
    }
    r = resolve(s, s, {})
    assert object_keys(r, "zz") == (True, {"type": "string"})


def test_scalar_branch_selection_by_type() -> None:
    s: dict[str, Any] = {"oneOf": [{"type": "string"}, {"type": ["integer", "null"]}]}
    assert resolve(s, s, 3) == {"type": ["integer", "null"]}
    assert resolve(s, s, None) == {"type": ["integer", "null"]}
    n: dict[str, Any] = {"anyOf": [{"type": "number", "minimum": 0}]}
    assert resolve(n, n, 3) == {"type": "number", "minimum": 0}
    assert resolve(n, n, "x") == {}


def test_base_siblings_merge_with_selected_branch() -> None:
    s: dict[str, Any] = {"description": "d", "anyOf": [{"type": "string", "format": "email"}]}
    assert resolve(s, s, "x") == {"description": "d", "type": "string", "format": "email"}


def test_no_combiners_returns_schema_unchanged() -> None:
    s: dict[str, Any] = {"type": "string", "minLength": 1}
    assert resolve(s, s, "x") == s


def test_resolved_schema_validates_like_original() -> None:
    r = resolve(PYD, PYD, {"addr": {"city": "x"}})
    jsonschema.Draft202012Validator.check_schema(r)


def test_object_keys_undeclared() -> None:
    assert object_keys({"properties": {"a": {}}}, "b")[0] is False


def test_object_keys_additional_true() -> None:
    assert object_keys({"properties": {}, "additionalProperties": True}, "b") == (True, {})


def test_object_keys_additional_dict() -> None:
    s = {"properties": {}, "additionalProperties": {"type": "string"}}
    assert object_keys(s, "b") == (True, {"type": "string"})


def test_object_keys_open_schema() -> None:
    assert object_keys({}, "b") == (True, {})
    assert object_keys({"type": "object"}, "b") == (True, {})
    assert object_keys(True, "b") == (True, {})  # type: ignore[arg-type]


def test_pattern_properties() -> None:
    s = {"properties": {}, "patternProperties": {"^x_": {"type": "string"}}}
    assert object_keys(s, "x_1") == (True, {"type": "string"})
    assert object_keys(s, "y_1")[0] is False


def test_required_keys() -> None:
    assert required_keys({"required": ["a", "b"]}) == {"a", "b"}
    assert required_keys({"required": "a"}) == frozenset()
    assert required_keys({}) == frozenset()


def test_item_schema_prefix_items() -> None:
    s = {"prefixItems": [{"type": "string"}], "items": {"type": "integer"}}
    assert item_schema(s, 0) == {"type": "string"}
    assert item_schema(s, 1) == {"type": "integer"}
    assert item_schema({"items": True}, 0) == {}
    assert item_schema({}, 0) == {}


def test_json_type_bool_not_int() -> None:
    assert json_type(True) == "boolean"
    values: list[Any] = [None, 1, 1.5, "s", [], {}]
    assert [json_type(v) for v in values] == [
        "null",
        "integer",
        "number",
        "string",
        "array",
        "object",
    ]
