"""Plug-in interfaces. Frozen in step 0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from switchboard.core.types import (
    Change,
    ChatRequest,
    ModelChoice,
    Provider,
    Session,
    ToolDef,
    ToolPlan,
    Trust,
)


@runtime_checkable
class Router(Protocol):
    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        """Choose the model. Must return ``session.pin`` unless ``request.is_new_user_turn``."""
        ...


@runtime_checkable
class ToolSelector(Protocol):
    def plan(self, tools: Sequence[ToolDef], provider: Provider, session: Session) -> ToolPlan:
        """Decide visible vs deferred tools. Called once per session."""
        ...


@runtime_checkable
class Minimizer(Protocol):
    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        """Return reduced arguments and one ``Change`` per altered or removed field."""
        ...
