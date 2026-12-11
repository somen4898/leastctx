"""Tier-based router: one model per conversation, changed only at a new user turn."""

from __future__ import annotations

from collections.abc import Mapping

from switchboard.config.schema import SwitchboardConfig
from switchboard.core.types import ChatRequest, ModelChoice, Session, Tier
from switchboard.router.classify import Classifier, litellm_heuristic_classifier

TIER_ORDER: tuple[Tier, ...] = ("simple", "medium", "complex", "reasoning")
DOWN_SWITCH_MIN_GAP = 2


def _ends_in_tool_result(request: ChatRequest) -> bool:
    """The last message is a tool message or carries a tool_result block: never a new turn."""
    messages = request.messages
    if not messages:
        return False
    last = messages[-1]
    if last.get("role") == "tool":
        return True
    content = last.get("content")
    return (
        last.get("role") == "user"
        and isinstance(content, list)
        and any(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content)
    )


class TieredRouter:
    def __init__(self, config: SwitchboardConfig, classify: Classifier | None = None) -> None:
        self._tiers: dict[Tier, str] = dict(config.router.tiers)
        if not self._tiers:
            raise ValueError("router.tiers is empty")
        self._classify = classify

    def _classifier(self) -> Classifier:
        if self._classify is None:
            self._classify = litellm_heuristic_classifier()
        return self._classify

    def _resolve(self, tier: Tier) -> tuple[Tier, str]:
        start = TIER_ORDER.index(tier)
        for candidate in (*TIER_ORDER[start:], *reversed(TIER_ORDER[:start])):
            if candidate in self._tiers:
                return candidate, self._tiers[candidate]
        raise ValueError("router.tiers is empty")  # unreachable: __init__ guarantees a tier

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        pin = session.pin
        if pin is not None and (_ends_in_tool_result(request) or not request.is_new_user_turn):
            return pin
        tier, model = self._resolve(self._classifier()(request))
        if pin is None:
            return ModelChoice(model, tier, f"tier {tier}", True)
        if pin.tier is None:
            return pin
        gap = TIER_ORDER.index(tier) - TIER_ORDER.index(pin.tier)
        switch = model != pin.model and (gap > 0 or -gap >= DOWN_SWITCH_MIN_GAP)
        if not switch:
            return pin
        return ModelChoice(model, tier, f"switch {pin.tier}->{tier}", True)
