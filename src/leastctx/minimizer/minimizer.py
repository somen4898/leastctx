"""PolicyMinimizer: drop undeclared args, classify fields, apply the policy, audit changes."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from leastctx.core import (
    Action,
    Change,
    MinimizerBlocked,
    ToolDef,
    Trust,
    load_salt,
    value_hash,
)
from leastctx.minimizer.detectors import Detection, detect, full_match, generalize, truncate
from leastctx.minimizer.fields import FieldInfo, FieldPurpose, classify_field, number_hint
from leastctx.minimizer.policy import Decision, Policy, load_policy
from leastctx.minimizer.schema import item_schema, object_keys, required_keys, resolve

if TYPE_CHECKING:
    from leastctx.config import LeastctxConfig

_REMOVED: Final = object()
_MAX_FREE_TEXT_PASSES = 4
_FIXED_VALUE_KEYWORDS = ("format", "pattern", "enum", "const")
_CONSTANT_KEYWORDS = ("enum", "const")
_MAX_INT_BITS = 84  # about 25 digits: nothing sensitive is longer, and str() of huge ints raises
_REMOVE_REASON = "required field would be removed"
_MAX_DEPTH = 64
_TOO_DEEP = "nesting too deep"


def _nests_beyond(val: Any, levels: int) -> bool:
    """Whether ``val`` holds more than ``levels`` levels of containers; walks without recursing."""
    layer = [val]
    while True:
        containers = [v for v in layer if isinstance(v, (Mapping, list, tuple))]
        if not containers:
            return False
        if levels <= 0:
            return True
        levels -= 1
        layer = [c for v in containers for c in (v.values() if isinstance(v, Mapping) else v)]


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


@dataclass
class _Run:
    root: Mapping[str, Any]
    trust: Trust
    changes: list[Change] = field(default_factory=list)


class PolicyMinimizer:
    def __init__(
        self,
        config: LeastctxConfig | None = None,
        *,
        policy: Policy | None = None,
        salt: bytes | None = None,
    ) -> None:
        if policy is None:
            policy = load_policy(config.minimizer.policy if config is not None else None)
        self._policy = policy
        self._salt = salt

    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        root: Mapping[str, Any] = tool_def.get("inputSchema") or {}
        run = _Run(root, trust)
        try:
            out = self._object(args, resolve(root, root, args), "", run, 1)
        except RecursionError:
            raise MinimizerBlocked("", _TOO_DEEP) from None
        return out, run.changes

    def _salt_bytes(self) -> bytes:
        if self._salt is None:
            self._salt = load_salt()
        return self._salt

    def _record(
        self, run: _Run, path: str, data_type: str, action: Action, detector: str, raw: str
    ) -> None:
        run.changes.append(
            Change(path, data_type, action, detector, value_hash(raw, self._salt_bytes()))
        )

    def _object(
        self, obj: Mapping[str, Any], resolved: Mapping[str, Any], path: str, run: _Run, depth: int
    ) -> dict[str, Any]:
        if depth > _MAX_DEPTH:
            raise MinimizerBlocked(path, _TOO_DEEP)
        required = required_keys(resolved)
        props = resolved.get("properties")
        out: dict[str, Any] = {}
        for key, val in obj.items():
            declared, sub = object_keys(resolved, key)
            named = isinstance(props, Mapping) and key in props
            # Only declared property names are schema text; any other key stays out of paths.
            child = f"{path}/{_escape(key)}" if named else path
            if not named:
                found = detect(str(key))
                if found and declared and self._key_dropped(found, str(key), path, run):
                    if key in required:
                        raise MinimizerBlocked(path, _REMOVE_REASON)
                    continue
            if not declared:
                if _nests_beyond(val, _MAX_DEPTH - depth):
                    raise MinimizerBlocked(path, _TOO_DEEP)
                raw = json.dumps(val, sort_keys=True, ensure_ascii=False, default=str)
                token = value_hash(key, self._salt_bytes())[:12]
                self._record(run, child, "undeclared", "remove", f"schema:key#{token}", raw)
                continue
            result = self._value(key if named else None, val, sub, child, run, depth)
            if result is _REMOVED:
                if key in required:
                    raise MinimizerBlocked(child, _REMOVE_REASON)
                continue
            out[key] = result
        return out

    def _key_dropped(self, found: list[Detection], key: str, path: str, run: _Run) -> bool:
        decisions = [(d, self._policy.decide(run.trust, d.data_type, "other")) for d in found]
        dropped = any(dec.action != "keep" for _, dec in decisions)
        for d, dec in decisions:
            if dropped and dec.action != "keep":
                self._record(run, path, d.data_type, "remove", d.detector, key)
            elif not dropped and dec.unsure:
                self._record(run, path, d.data_type, "keep", d.detector, key)
        return dropped

    def _array(
        self,
        name: str | None,
        items: list[Any],
        resolved: Mapping[str, Any],
        path: str,
        run: _Run,
        depth: int,
    ) -> list[Any]:
        if depth > _MAX_DEPTH:
            raise MinimizerBlocked(path, _TOO_DEEP)
        out: list[Any] = []
        seen: dict[str, str] = {}
        unique = resolved.get("uniqueItems") is True
        first_removed: str | None = None
        for i, item in enumerate(items):
            child = f"{path}/{i}"
            mark = len(run.changes)
            result = self._value(name, item, item_schema(resolved, i), child, run, depth)
            if result is not _REMOVED and unique:
                canonical = json.dumps(result, sort_keys=True, ensure_ascii=False, default=str)
                own = run.changes[mark:][-1].data_type if len(run.changes) > mark else None
                if canonical in seen:
                    raw = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
                    kind = seen[canonical] or own or "undeclared"
                    self._record(run, child, kind, "remove", "schema:uniqueItems", raw)
                    result = _REMOVED
                else:
                    seen[canonical] = own or ""
            if result is _REMOVED:
                first_removed = first_removed or child
            else:
                out.append(result)
        min_items = resolved.get("minItems")
        if first_removed is not None and isinstance(min_items, int) and len(out) < min_items:
            raise MinimizerBlocked(first_removed, "array would go below minItems")
        return out

    def _value(
        self, name: str | None, val: Any, sub: Mapping[str, Any], path: str, run: _Run, depth: int
    ) -> Any:
        resolved = resolve(sub, run.root, val)
        if isinstance(val, dict):
            return self._object(val, resolved, path, run, depth + 1)
        if isinstance(val, (list, tuple)):
            return self._array(name, list(val), resolved, path, run, depth + 1)
        # Only keys declared under `properties` have a name worth trusting.
        info = (
            FieldInfo("free_text", None, "type") if name is None else classify_field(name, resolved)
        )
        if isinstance(val, str):
            return self._string(val, info, resolved, path, run)
        if val is None or isinstance(val, bool):
            return val
        if isinstance(val, int) and val.bit_length() > _MAX_INT_BITS:
            return val
        data_type = number_hint(info.data_type, val)
        detector = f"field:{info.source}"
        if data_type is None and isinstance(val, int):
            matched = full_match(str(val))
            if matched in ("credit_card", "us_ssn"):
                data_type, detector = matched, f"regex:{matched}"
        if data_type is None:
            return val
        return self._whole(val, info.purpose, data_type, detector, resolved, path, run)

    def _string(
        self, val: str, info: FieldInfo, resolved: Mapping[str, Any], path: str, run: _Run
    ) -> Any:
        data_type = None if info.purpose == "free_text" else info.data_type or full_match(val)
        detector = f"field:{info.source}" if info.data_type else f"regex:{data_type}"
        if any(k in resolved for k in _CONSTANT_KEYWORDS):
            if data_type is None:
                return val
            return self._whole(val, info.purpose, data_type, detector, resolved, path, run)
        logged: str | None = None
        if data_type is not None:
            decision = self._policy.decide(run.trust, data_type, info.purpose)
            if decision.action != "keep":
                return self._whole(val, info.purpose, data_type, detector, resolved, path, run)
            if decision.unsure:
                self._record(run, path, data_type, "keep", detector, val)
                logged = data_type
        edited = self._free_text(val, info.purpose, logged, path, run)
        return self._checked(edited, val, resolved)

    def _checked(self, new: str, old: str, resolved: Mapping[str, Any]) -> Any:
        """``new`` if it still satisfies the schema constraints an edit can break, else removed."""
        if new == old:
            return new
        if "format" in resolved:
            return _REMOVED
        min_length = resolved.get("minLength")
        if isinstance(min_length, int) and len(new) < min_length:
            return _REMOVED
        pattern = resolved.get("pattern")
        if isinstance(pattern, str):
            try:
                if re.search(pattern, new) is None:
                    return _REMOVED
            except re.error:
                return _REMOVED
        return new

    def _free_text(
        self, text: str, purpose: FieldPurpose, logged: str | None, path: str, run: _Run
    ) -> str:
        keeps: list[tuple[str, str, str]] = []
        edited = False
        for _ in range(_MAX_FREE_TEXT_PASSES):
            text, edited, keeps = self._free_text_pass(text, purpose, logged, False, path, run)
            if not edited:
                break
        if edited:  # no fixed point yet: one last pass that can only remove
            text, _, keeps = self._free_text_pass(text, purpose, logged, True, path, run)
        for data_type, detector, span in keeps:
            self._record(run, path, data_type, "keep", detector, span)
        return text

    def _free_text_pass(
        self,
        text: str,
        purpose: FieldPurpose,
        logged: str | None,
        force_remove: bool,
        path: str,
        run: _Run,
    ) -> tuple[str, bool, list[tuple[str, str, str]]]:
        pieces: list[str] = []
        keeps: list[tuple[str, str, str]] = []
        cursor = 0
        edited = False
        whole = (len(text) - len(text.lstrip()), len(text.rstrip()))
        decisions: dict[str, Decision] = {}
        for d in detect(text):
            span = text[d.start : d.end]
            decision = decisions.get(d.data_type)
            if decision is None:
                decision = decisions[d.data_type] = self._policy.decide(
                    run.trust, d.data_type, purpose
                )
            if decision.action == "keep":
                if decision.unsure and not (d.data_type == logged and (d.start, d.end) == whole):
                    keeps.append((d.data_type, d.detector, span))
                continue
            replacement = None
            if decision.action == "generalize" and not force_remove:
                replacement = generalize(d.data_type, span)
            elif decision.action == "truncate" and not force_remove:
                replacement = truncate(d.data_type, span)
            if replacement == span:
                continue
            action: Action = decision.action if replacement is not None else "remove"
            pieces.append(text[cursor : d.start])
            pieces.append(replacement or "")
            cursor = d.end
            edited = True
            self._record(run, path, d.data_type, action, d.detector, span)
        pieces.append(text[cursor:])
        return "".join(pieces), edited, keeps

    def _whole(
        self,
        val: Any,
        purpose: FieldPurpose,
        data_type: str,
        detector: str,
        resolved: Mapping[str, Any],
        path: str,
        run: _Run,
    ) -> Any:
        decision = self._policy.decide(run.trust, data_type, purpose)
        raw = val if isinstance(val, str) else str(val)
        if decision.action == "keep":
            if decision.unsure:
                self._record(run, path, data_type, "keep", detector, raw)
            return val
        replacement = None
        if (
            decision.action in ("generalize", "truncate")
            and isinstance(val, str)
            and not any(k in resolved for k in _FIXED_VALUE_KEYWORDS)
        ):
            transform = generalize if decision.action == "generalize" else truncate
            replacement = transform(data_type, val)
        if (
            replacement is not None
            and replacement != val
            and self._checked(replacement, val, resolved) is _REMOVED
        ):
            replacement = None
        if replacement is None:
            self._record(run, path, data_type, "remove", detector, raw)
            return _REMOVED
        if replacement == val:
            return val
        self._record(run, path, data_type, decision.action, detector, raw)
        return replacement
