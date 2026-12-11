"""Provider families and how each one handles deferred tools."""

from __future__ import annotations

import re

_OPENAI_GPT = re.compile(r"gpt-(\d+)(?:\.(\d+))?")
_CLAUDE = re.compile(r"claude-(?:opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?!\d)")

API_KEY_ENV = {
    prefix: f"{prefix.upper()}_API_KEY"
    for prefix in (
        "anthropic",
        "openai",
        "azure",
        "gemini",
        "mistral",
        "groq",
        "deepseek",
        "xai",
        "openrouter",
        "cohere",
    )
}


def search_family(litellm_model: str) -> str:
    """``anthropic`` (Claude 4.5+), ``openai`` (gpt-5.4+, hosted tool search) or ``other``."""
    model = litellm_model.removeprefix("openai/responses/")
    if model != litellm_model:
        model = "openai/" + model
    if model.startswith("anthropic/"):
        match = _CLAUDE.match(model.removeprefix("anthropic/"))
        if match and (int(match[1]), int(match[2] or 0)) >= (4, 5):
            return "anthropic"
    if model.startswith("openai/"):
        match = _OPENAI_GPT.match(model.removeprefix("openai/"))
        if match and (int(match[1]), int(match[2] or 0)) >= (5, 4):
            return "openai"
    return "other"


def deferred_tools_mode(family: str) -> str:
    """LiteLLM ``model_info.deferred_tools`` value for a family."""
    return {"anthropic": "passthrough", "openai": "native"}.get(family, "drop")
