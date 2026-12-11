"""Shared data shapes. Frozen in step 0: change only by agreement across workers."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, get_args

Tier: TypeAlias = Literal["simple", "medium", "complex", "reasoning"]
Trust: TypeAlias = Literal["internal", "partner", "third_party"]
PlanMode: TypeAlias = Literal["native", "fallback", "passthrough"]
Action: TypeAlias = Literal["keep", "generalize", "truncate", "remove"]

SensitiveDataType: TypeAlias = Literal[
    "email",
    "phone",
    "credit_card",
    "us_ssn",
    "secret",
    "street_address",
    "date_of_birth",
    "ip_address",
    "url",
    "person_name",
    "undeclared",
]
SENSITIVE_DATA_TYPES: tuple[SensitiveDataType, ...] = get_args(SensitiveDataType)
"""Shared vocabulary for ``Change.data_type`` and policy rows."""

ToolDef: TypeAlias = Mapping[str, Any]
"""A tool definition: ``name``, ``description`` and ``inputSchema`` (JSON Schema), as in MCP."""

Provider: TypeAlias = str
"""Provider family the request goes to, e.g. ``"anthropic"``, ``"openai"``."""


@dataclass(frozen=True)
class ChatRequest:
    """An OpenAI chat-completions request body plus the session it belongs to."""

    session_id: str
    body: Mapping[str, Any]

    @property
    def messages(self) -> list[Mapping[str, Any]]:
        return list(self.body.get("messages", []))

    @property
    def is_new_user_turn(self) -> bool:
        """True when the last message is new user input (the only point a model may change).

        A tool-role message, or a user-role message containing any ``tool_result`` block
        (Anthropic shape, even mixed with text), is a tool-chain step, not a new user turn.
        """
        msgs = self.messages
        if not msgs or msgs[-1].get("role") != "user":
            return False
        content = msgs[-1].get("content")
        if isinstance(content, list):
            return not any(
                isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content
            )
        return True


@dataclass(frozen=True)
class ModelChoice:
    model: str
    tier: Tier | None
    reason: str
    pinned: bool


@dataclass(frozen=True)
class ToolPlan:
    """Which tools the model sees for a whole session. Computed once per session.

    ``always_loaded`` and ``deferred`` hold tool names. In ``fallback`` mode
    ``always_loaded`` may also name synthetic tools (``search_tools``, ``call_tool``).
    """

    mode: PlanMode
    always_loaded: tuple[str, ...]
    deferred: tuple[str, ...]


class MinimizerBlocked(Exception):
    """Raised by a minimizer to refuse a call outright.

    The message is built from ``field_path`` and ``reason`` only; ``reason`` must never
    contain the raw argument value.
    """

    def __init__(self, field_path: str, reason: str) -> None:
        self.field_path = field_path
        self.reason = reason
        super().__init__(f"tool call blocked at {field_path}: {reason}")


@dataclass(frozen=True)
class Change:
    """One audited minimizer decision. ``value_hash`` is an HMAC, never the raw value.

    ``field_path`` is a JSON Pointer (RFC 6901) into the tool arguments, e.g. ``/to/0``.
    """

    field_path: str
    data_type: str
    action: Action
    detector: str
    value_hash: str


@dataclass(frozen=True)
class TraceEvent:
    """OpenTelemetry-compatible event: ``stage`` maps to the event name,
    ``timestamp`` is Unix epoch nanoseconds, ``payload`` maps to attributes."""

    session_id: str
    stage: str
    timestamp: int
    payload: Mapping[str, Any]

    @classmethod
    def now(cls, session_id: str, stage: str, payload: Mapping[str, Any]) -> TraceEvent:
        return cls(session_id, stage, time.time_ns(), payload)


@dataclass
class Session:
    """Per-conversation state. Mutable; owned by a session store."""

    session_id: str
    last_active: float
    pin: ModelChoice | None = None
    tool_plan: ToolPlan | None = None
    extra: dict[str, Any] = field(default_factory=dict)
