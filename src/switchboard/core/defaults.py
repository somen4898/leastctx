"""No-op implementations of each interface, for integration and as contract-test baselines."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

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


class PassthroughRouter:
    """Uses the model the client asked for; honours an existing pin mid tool-chain."""

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        if session.pin is not None and not request.is_new_user_turn:
            return session.pin
        return ModelChoice(
            model=str(request.body["model"]), tier=None, reason="passthrough", pinned=False
        )


class PassthroughToolSelector:
    """Shows every tool, defers none."""

    def plan(self, tools: Sequence[ToolDef], provider: Provider, session: Session) -> ToolPlan:
        return ToolPlan(
            mode="passthrough",
            always_loaded=tuple(str(t["name"]) for t in tools),
            deferred=(),
        )


class IdentityMinimizer:
    """Returns the arguments unchanged."""

    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        return copy.deepcopy(dict(args)), []
