"""PolicyMinimizer: drop undeclared args, classify fields, apply the policy, audit changes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from switchboard.core import (
    Action,
    Change,
    MinimizerBlocked,
    ToolDef,
    Trust,
    load_salt,
    value_hash,
)
from switchboard.minimizer.detectors import detect, full_match, generalize, truncate
from switchboard.minimizer.fields import FieldPurpose, classify_field
from switchboard.minimizer.policy import Policy, load_policy
from switchboard.minimizer.schema import item_schema, object_keys, required_keys, resolve

if TYPE_CHECKING:
    from switchboard.config import SwitchboardConfig

_REMOVED: Final = object()
_MAX_FREE_TEXT_PASSES = 4
_FIXED_VALUE_KEYWORDS = ("format", "pattern", "enum", "const")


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
        config: SwitchboardConfig | None = None,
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
        out = self._object(args, resolve(root, root, args), "", run)
        return out, run.changes

    def _record(
        self, run: _Run, path: str, data_type: str, action: Action, detector: str, raw: str
    ) -> None:
        if self._salt is None:
            self._salt = load_salt()
        run.changes.append(Change(path, data_type, action, detector, value_hash(raw, self._salt)))

    def _object(
        self, obj: Mapping[str, Any], resolved: Mapping[str, Any], path: str, run: _Run
    ) -> dict[str, Any]:
        required = required_keys(resolved)
        out: dict[str, Any] = {}
        for key, val in obj.items():
            child = f"{path}/{_escape(str(key))}"
            declared, sub = object_keys(resolved, key)
            if not declared:
                raw = json.dumps(val, sort_keys=True, ensure_ascii=False, default=str)
                self._record(run, child, "undeclared", "remove", "schema", raw)
                continue
            result = self._value(key, val, sub, child, run)
            if result is _REMOVED:
                if key in required:
                    raise MinimizerBlocked(child, "required field would be removed")
                continue
            out[key] = result
        return out

    def _array(
        self, name: str, items: list[Any], resolved: Mapping[str, Any], path: str, run: _Run
    ) -> list[Any]:
        out: list[Any] = []
        first_removed: str | None = None
        for i, item in enumerate(items):
            child = f"{path}/{i}"
            result = self._value(name, item, item_schema(resolved, i), child, run)
            if result is _REMOVED:
                first_removed = first_removed or child
            else:
                out.append(result)
        min_items = resolved.get("minItems")
        if first_removed is not None and isinstance(min_items, int) and len(out) < min_items:
            raise MinimizerBlocked(first_removed, "array would go below minItems")
        return out

    def _value(self, name: str, val: Any, sub: Mapping[str, Any], path: str, run: _Run) -> Any:
        resolved = resolve(sub, run.root, val)
        if isinstance(val, dict):
            return self._object(val, resolved, path, run)
        if isinstance(val, (list, tuple)):
            return self._array(name, list(val), resolved, path, run)
        info = classify_field(name, resolved)
        if info.purpose == "free_text" and isinstance(val, str):
            return self._free_text(val, path, run)
        return self._leaf(
            val, info.purpose, info.data_type, f"field:{info.source}", resolved, path, run
        )

    def _free_text(self, text: str, path: str, run: _Run) -> str:
        keeps: list[tuple[str, str, str]] = []
        for _ in range(_MAX_FREE_TEXT_PASSES):
            text, edited, keeps = self._free_text_pass(text, path, run)
            if not edited:
                break
        for data_type, detector, span in keeps:
            self._record(run, path, data_type, "keep", detector, span)
        return text

    def _free_text_pass(
        self, text: str, path: str, run: _Run
    ) -> tuple[str, bool, list[tuple[str, str, str]]]:
        pieces: list[str] = []
        keeps: list[tuple[str, str, str]] = []
        cursor = 0
        edited = False
        for d in detect(text):
            span = text[d.start : d.end]
            decision = self._policy.decide(run.trust, d.data_type, "free_text")
            if decision.action == "keep":
                if decision.unsure:
                    keeps.append((d.data_type, d.detector, span))
                continue
            replacement = None
            if decision.action == "generalize":
                replacement = generalize(d.data_type, span)
            elif decision.action == "truncate":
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

    def _leaf(
        self,
        val: Any,
        purpose: FieldPurpose,
        data_type: str | None,
        detector: str,
        resolved: Mapping[str, Any],
        path: str,
        run: _Run,
    ) -> Any:
        if data_type is None:
            if not isinstance(val, str):
                return val
            data_type = full_match(val)
            if data_type is None:
                return val
            detector = f"regex:{data_type}"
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
        if replacement is None:
            self._record(run, path, data_type, "remove", detector, raw)
            return _REMOVED
        if replacement == val:
            return val
        self._record(run, path, data_type, decision.action, detector, raw)
        return replacement
