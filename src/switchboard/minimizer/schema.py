"""JSON Schema helpers: resolve $ref/allOf/anyOf/oneOf and answer "is this key declared?".

Safety rule: a key is only reported undeclared when no reachable branch declares it or
leaves it open. When in doubt, a schema is treated as open.
"""

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote

_MAX_DEPTH = 16
_COMBINERS = ("$ref", "allOf", "anyOf", "oneOf")
_OBJECT_KEYS = frozenset({"properties", "patternProperties", "required", "additionalProperties"})
_MISSING: Any = object()


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    return "object"


def _pointer(root: Any, ref: str) -> Any:
    if not ref.startswith("#"):
        return _MISSING
    node = root
    for raw in ref[1:].split("/")[1:] if ref != "#" else ():
        part = unquote(raw).replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return _MISSING
    return node


def _allows(schema: Mapping[str, Any], json_name: str) -> bool:
    t = schema.get("type")
    if t is None:
        return True
    names = [t] if isinstance(t, str) else t if isinstance(t, list) else []
    return json_name in names or (json_name == "integer" and "number" in names)


def _matches(schema: Mapping[str, Any], value: Any) -> bool:
    t = schema.get("type")
    if t is None:
        return True
    names = [t] if isinstance(t, str) else t if isinstance(t, list) else []
    name = json_type(value)
    return name in names or (name == "integer" and "number" in names)


def _is_open(p: Mapping[str, Any]) -> bool:
    ap = p.get("additionalProperties", _MISSING)
    if ap is True or (ap is not False and not isinstance(ap, Mapping) and ap is not _MISSING):
        return True
    return ap is _MISSING and "properties" not in p and "patternProperties" not in p


def _merge(own: dict[str, Any], parts: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not parts:
        return own
    result = own
    members: list[Mapping[str, Any]] = [own] if _OBJECT_KEYS & own.keys() else []
    for p in parts:
        for k, v in p.items():
            if k not in _OBJECT_KEYS:
                result.setdefault(k, v)
        if _allows(p, "object"):
            members.append(p)
    if not members:
        return result
    for k in _OBJECT_KEYS:
        result.pop(k, None)
    props: dict[str, Any] = {}
    patterns: dict[str, Any] = {}
    required: list[str] = []
    for m in members:
        for key, source in (("properties", props), ("patternProperties", patterns)):
            sub = m.get(key)
            if isinstance(sub, Mapping):
                for name, s in sub.items():
                    source.setdefault(name, s)
        req = m.get("required")
        if isinstance(req, list):
            required.extend(r for r in req if isinstance(r, str) and r not in required)
    if props:
        result["properties"] = props
    if patterns:
        result["patternProperties"] = patterns
    if required:
        result["required"] = required
    if any(_is_open(m) for m in members):
        result["additionalProperties"] = True
    else:
        dicts = [
            m["additionalProperties"]
            for m in members
            if isinstance(m.get("additionalProperties"), Mapping)
        ]
        if len(dicts) == 1:
            result["additionalProperties"] = dicts[0]
        elif dicts:
            result["additionalProperties"] = True
        elif all(m.get("additionalProperties", _MISSING) is False for m in members):
            result["additionalProperties"] = False
    return result


def _flat(
    schema: Any, root: Mapping[str, Any], value: Any, seen: frozenset[str], depth: int
) -> Mapping[str, Any]:
    if not isinstance(schema, Mapping) or depth > _MAX_DEPTH:
        return {}
    if not any(k in schema for k in _COMBINERS):
        return schema
    own = {k: v for k, v in schema.items() if k not in _COMBINERS}
    parts: list[Mapping[str, Any]] = []
    ref = schema.get("$ref")
    if ref is not None:
        if not isinstance(ref, str) or ref in seen:
            return {}
        target = _pointer(root, ref)
        if target is _MISSING:
            return {}
        parts.append(_flat(target, root, value, seen | {ref}, depth + 1))
        if not parts[0] and len(schema) == 1:
            return {}
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        parts.extend(_flat(b, root, value, seen, depth + 1) for b in all_of)
    is_dict = isinstance(value, dict)
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        if not isinstance(branches, list):
            continue
        for b in branches:
            f = _flat(b, root, value, seen, depth + 1)
            if is_dict:
                if _allows(f, "object"):
                    parts.append(f)
            elif _matches(f, value):
                parts.append(f)
                break
    return _merge(own, parts)


def resolve(schema: Mapping[str, Any], root: Mapping[str, Any], value: Any) -> Mapping[str, Any]:
    return _flat(schema, root, value, frozenset(), 0)


def object_keys(schema: Mapping[str, Any], key: str) -> tuple[bool, Mapping[str, Any]]:
    if not isinstance(schema, Mapping):
        return True, {}
    props = schema.get("properties")
    if isinstance(props, Mapping) and key in props:
        sub = props[key]
        return True, sub if isinstance(sub, Mapping) else {}
    patterns = schema.get("patternProperties")
    if isinstance(patterns, Mapping):
        for pattern, sub in patterns.items():
            try:
                hit = re.search(pattern, key) is not None
            except re.error:
                return True, {}
            if hit:
                return True, sub if isinstance(sub, Mapping) else {}
    ap = schema.get("additionalProperties", _MISSING)
    if isinstance(ap, Mapping):
        return True, ap
    return _is_open(schema), {}


def required_keys(schema: Mapping[str, Any]) -> frozenset[str]:
    req = schema.get("required")
    if not isinstance(req, list):
        return frozenset()
    return frozenset(r for r in req if isinstance(r, str))


def item_schema(schema: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    prefix = schema.get("prefixItems")
    if isinstance(prefix, list) and 0 <= index < len(prefix) and isinstance(prefix[index], Mapping):
        return prefix[index]  # type: ignore[no-any-return]
    items = schema.get("items")
    return items if isinstance(items, Mapping) else {}
