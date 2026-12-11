"""LiteLLM pre-call hook: applies the router and the per-session tool plan."""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

from switchboard.core.hashing import value_hash
from switchboard.core.interfaces import Router, ToolSelector
from switchboard.core.sessions import InMemorySessionStore
from switchboard.core.trace import TraceSink
from switchboard.core.types import ChatRequest, Session, ToolPlan, TraceEvent
from switchboard.gateway.session_id import session_id_for
from switchboard.tools.convert import openai_to_tooldef, tool_name
from switchboard.tools.render import render_tools
from switchboard.tools.selector import stored_plan

CHAT_CALL_TYPES = ("completion", "acompletion")
ROUTED_CALL_TYPES = (*CHAT_CALL_TYPES, "anthropic_messages")

_WARNED: set[str] = set()


def warn_once(kind: str, message: str) -> bool:
    """Print a gateway warning to stderr once per process per kind; True when printed."""
    if kind in _WARNED:
        return False
    _WARNED.add(kind)
    print(f"switchboard gateway: warning: {message}", file=sys.stderr)
    return True


def reset_warnings() -> None:
    """Forget which warnings were printed (tests only)."""
    _WARNED.clear()


def _number(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def cost_event(slo: Mapping[str, Any]) -> TraceEvent | None:
    """Trace event from a LiteLLM standard logging object; None without a session id."""
    sid = slo.get("session_id")
    if not sid:
        return None
    breakdown = slo.get("cost_breakdown")
    parts: Mapping[str, Any] = breakdown if isinstance(breakdown, Mapping) else {}
    return TraceEvent.now(
        str(sid),
        "gateway.cost",
        {
            "model": slo.get("model"),
            "response_cost": _number(slo.get("response_cost")),
            "input_cost": _number(parts.get("input_cost")),
            "output_cost": _number(parts.get("output_cost")),
            "cache_read_cost": _number(parts.get("cache_read_cost")),
            "cache_creation_cost": _number(parts.get("cache_creation_cost")),
        },
    )


def _is_function_tool(tool: Any) -> bool:
    return (
        isinstance(tool, Mapping)
        and tool.get("type") == "function"
        and isinstance(tool.get("function"), Mapping)
    )


def _any_name(tool: Any) -> str:
    if _is_function_tool(tool):
        return tool_name(tool)
    if isinstance(tool, Mapping):
        return str(tool.get("name") or tool.get("type"))
    return str(tool)


def caller_id(user_api_key_dict: Any) -> str:
    """Who is calling: user id, else the stored key hash, else the key, else anonymous."""
    for attr, prefix in (("user_id", "u:"), ("token", "t:"), ("api_key", "k:")):
        value = getattr(user_api_key_dict, attr, None)
        if value:
            return f"{prefix}{value}"
    return "anonymous"


class SwitchboardHook(CustomLogger):
    def __init__(
        self,
        router: Router,
        selector: ToolSelector,
        store: InMemorySessionStore,
        sink: TraceSink,
        model_families: Mapping[str, str],
        *,
        salt: bytes,
    ) -> None:
        super().__init__()
        self.router = router
        self.selector = selector
        self.store = store
        self.sink = sink
        self.model_families = model_families
        self.salt = salt

    async def async_pre_call_hook(
        self, user_api_key_dict: Any, cache: Any, data: dict[str, Any], call_type: Any
    ) -> dict[str, Any]:
        request = data.get("proxy_server_request")
        headers = request.get("headers") if isinstance(request, Mapping) else None
        return self.prepare(
            data,
            headers if isinstance(headers, Mapping) else {},
            call_type,
            caller=caller_id(user_api_key_dict),
        )

    async def async_log_success_event(
        self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        slo = kwargs.get("standard_logging_object")
        event = cost_event(slo) if isinstance(slo, Mapping) else None
        if event is not None:
            self.sink.emit(event)

    def prepare(
        self,
        data: dict[str, Any],
        headers: Mapping[str, str],
        call_type: str,
        caller: str = "anonymous",
    ) -> dict[str, Any]:
        if call_type not in ROUTED_CALL_TYPES:
            return data
        raw_id = session_id_for(data, headers, self.salt)
        sid = "s-" + value_hash(f"{caller}\x00{raw_id}", self.salt)[:32]
        session = self.store.get(sid)
        data["litellm_session_id"] = sid

        choice = self.router.pick(ChatRequest(sid, data), session)
        session.pin = choice
        data["model"] = choice.model
        self._emit(
            sid,
            "gateway.route",
            {"model": choice.model, "tier": choice.tier, "reason": choice.reason},
        )

        tools = data.get("tools")
        if call_type in CHAT_CALL_TYPES and tools:
            family = self.model_families.get(choice.model, "other")
            data["tools"] = self._render(session, tools, family)
        return data

    def _render(self, session: Session, tools: list[dict[str, Any]], family: str) -> list[Any]:
        if stored_plan(session, family) is None and not all(_is_function_tool(t) for t in tools):
            self._emit(
                session.session_id,
                "gateway.tools",
                {"family": family, "mode": "passthrough", "skipped": "non_function_tools"},
            )
            return tools
        all_defs: dict[str, list[dict[str, Any]]] = session.extra.setdefault("tool_defs", {})
        plan = stored_plan(session, family)
        if plan is not None and plan.mode == "passthrough":
            return self._passthrough(session, tools, family)
        if plan is None or family not in all_defs:
            plan = self.selector.plan([openai_to_tooldef(t) for t in tools], family, session)
            if plan.mode == "passthrough":
                return self._passthrough(session, tools, family)
            all_defs[family] = copy.deepcopy(tools)
        else:
            self._handle_unplanned(session, tools, family, plan, all_defs[family])

        rendered = render_tools(plan, all_defs[family], family)
        deferred = sum(1 for t in rendered if t.get("defer_loading") is True)
        self._emit(
            session.session_id,
            "gateway.tools",
            {
                "family": family,
                "mode": plan.mode,
                "visible_count": len(rendered) - deferred,
                "deferred_count": deferred,
            },
        )
        return rendered

    def _passthrough(self, session: Session, tools: list[Any], family: str) -> list[Any]:
        self._emit(
            session.session_id,
            "gateway.tools",
            {
                "family": family,
                "mode": "passthrough",
                "visible_count": len(tools),
                "deferred_count": 0,
            },
        )
        return tools

    def _handle_unplanned(
        self,
        session: Session,
        tools: list[dict[str, Any]],
        family: str,
        plan: ToolPlan,
        stored: list[dict[str, Any]],
    ) -> None:
        known = {tool_name(d) for d in stored}
        new = [t for t in tools if _any_name(t) not in known]
        native = plan.mode == "native"
        if native:
            stored.extend(copy.deepcopy(t) for t in new if _is_function_tool(t))
        reported: list[str] = session.extra.setdefault("reported_unplanned", {}).setdefault(
            family, []
        )
        appendable = {_any_name(t): native and _is_function_tool(t) for t in new}
        names = sorted(set(appendable) - set(reported))
        if not names:
            return
        reported.extend(names)
        hidden = sum(1 for n in names if not appendable[n])
        self._emit(
            session.session_id,
            "gateway.tools.unplanned",
            {"family": family, "names": names, "appended": hidden == 0},
        )
        if hidden and warn_once(
            "unplanned_tools_hidden",
            f"{hidden} tool(s) added mid-session stay hidden until a new session",
        ):
            self._emit(
                session.session_id,
                "gateway.warning",
                {"kind": "unplanned_tools_hidden", "count": hidden},
            )

    def _emit(self, sid: str, stage: str, payload: Mapping[str, Any]) -> None:
        self.sink.emit(TraceEvent.now(sid, stage, payload))
