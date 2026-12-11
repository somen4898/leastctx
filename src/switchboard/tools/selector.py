from __future__ import annotations

from collections.abc import Sequence

from switchboard.config.schema import SwitchboardConfig
from switchboard.core.types import Provider, Session, ToolDef, ToolPlan
from switchboard.tools.convert import tool_name

PASSTHROUGH_MAX_TOOLS = 20
NATIVE_PROVIDERS = frozenset({"anthropic", "openai"})
SEARCH_TOOLS = "search_tools"
CALL_TOOL = "call_tool"


def stored_plan(session: Session, provider: str) -> ToolPlan | None:
    plans: dict[str, ToolPlan] = session.extra.get("tool_plans", {})
    return plans.get(provider)


def _plan(
    tools: Sequence[ToolDef], provider: Provider, session: Session, *, allow_fallback: bool
) -> ToolPlan:
    existing = stored_plan(session, provider)
    if existing is not None:
        return existing
    names = tuple(tool_name(t) for t in tools)
    plan: ToolPlan
    if len(names) <= PASSTHROUGH_MAX_TOOLS:
        plan = ToolPlan("passthrough", names, ())
    elif provider in NATIVE_PROVIDERS:
        plan = ToolPlan("native", (), names)
    elif allow_fallback:
        plan = ToolPlan("fallback", (SEARCH_TOOLS, CALL_TOOL), names)
    else:
        plan = ToolPlan("passthrough", names, ())
    session.extra.setdefault("tool_plans", {})[provider] = plan
    if session.tool_plan is None:
        session.tool_plan = plan
    return plan


class ProviderToolSelector:
    """Native tool search for Anthropic and OpenAI; passthrough everywhere else."""

    def __init__(self, config: SwitchboardConfig | None = None) -> None:
        self.config = config

    def plan(self, tools: Sequence[ToolDef], provider: Provider, session: Session) -> ToolPlan:
        return _plan(tools, provider, session, allow_fallback=False)


class FallbackToolSelector:
    """Experimental. Lexical BM25 search_tools/call_tool fallback; recall@5 is 0.43 on the frozen
    fixture against the 0.95 design target, and the comparison against LiteLLM's deferred_tools
    emulate mode has not been run. Opt-in only; the gateway does not execute
    search_tools/call_tool.

    Like ProviderToolSelector, but large tool sets on other providers get search_tools.
    """

    def __init__(self, config: SwitchboardConfig | None = None) -> None:
        self.config = config

    def plan(self, tools: Sequence[ToolDef], provider: Provider, session: Session) -> ToolPlan:
        return _plan(tools, provider, session, allow_fallback=True)
