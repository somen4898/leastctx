"""Provider families and how each one handles deferred tools."""

from __future__ import annotations

import re

_OPENAI_GPT = re.compile(r"gpt-(\d+)(?:\.(\d+))?")
_CLAUDE = re.compile(r"claude-(?:(?:opus|sonnet|haiku)-(\d+)|(\d+))")


def search_family(litellm_model: str) -> str:
    """``anthropic``, ``openai`` (gpt-5.4 and newer, hosted tool search) or ``other``."""
    model = litellm_model.removeprefix("openai/responses/")
    if model != litellm_model:
        model = "openai/" + model
    if model.startswith("anthropic/"):
        match = _CLAUDE.match(model.removeprefix("anthropic/"))
        return "anthropic" if match and int(match[1] or match[2]) >= 4 else "other"
    if model.startswith("openai/"):
        match = _OPENAI_GPT.match(model.removeprefix("openai/"))
        if match and (int(match[1]), int(match[2] or 0)) >= (5, 4):
            return "openai"
    return "other"


def deferred_tools_mode(family: str) -> str:
    """LiteLLM ``model_info.deferred_tools`` value for a family."""
    return {"anthropic": "passthrough", "openai": "native"}.get(family, "drop")
