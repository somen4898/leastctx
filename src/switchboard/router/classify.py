"""Prompt classification for the tiered router."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, cast

from switchboard.core.types import ChatRequest, Tier

Classifier = Callable[[ChatRequest], Tier]


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part["text"])
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text" and "text" in part
        )
    return ""


def last_user_text(request: ChatRequest) -> str:
    """Text of the last user message that has any; tool-result-only messages are skipped."""
    for message in reversed(request.messages):
        if message.get("role") != "user":
            continue
        text = _text_of(message.get("content"))
        if text:
            return text
    return ""


def system_text(request: ChatRequest) -> str | None:
    parts = [_text_of(request.body.get("system"))]
    parts += [_text_of(m.get("content")) for m in request.messages if m.get("role") == "system"]
    parts = [p for p in parts if p]
    return "\n".join(parts) if parts else None


def litellm_heuristic_classifier() -> Classifier:
    """LiteLLM's offline heuristic ``ComplexityRouter``; makes no network calls."""
    from litellm.router import Router
    from litellm.router_api import RoutingContext
    from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
        )
        dummy = Router(
            model_list=[
                {
                    "model_name": "small",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "x"},
                }
            ]
        )
        complexity = ComplexityRouter(
            "auto",
            RoutingContext(dummy),
            {
                "classifier_type": "heuristic",
                "tiers": {t: "small" for t in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")},
            },
        )

    def classify(request: ChatRequest) -> Tier:
        tier, _score, _signals = complexity.classify(last_user_text(request), system_text(request))
        return cast(Tier, str(tier.value).lower())

    return classify
