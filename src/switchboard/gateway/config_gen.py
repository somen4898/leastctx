"""Generate the LiteLLM proxy config from ``switchboard.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from switchboard.config.schema import SwitchboardConfig
from switchboard.gateway.providers import API_KEY_ENV, deferred_tools_mode, search_family
from switchboard.router.tiered import TIER_ORDER

HOOK_PATH = "switchboard.gateway.entry.hook"
GATEWAY_ENV = {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}

_RESPONSES = "openai/responses/"


def _deployment(model: str) -> dict[str, Any]:
    if "/" not in model:
        raise ValueError(
            f"router.tiers: model '{model}' needs a provider prefix, "
            "e.g. anthropic/claude-sonnet-4-5"
        )
    family = search_family(model)
    litellm_model = model
    if family == "openai" and not model.startswith(_RESPONSES):
        litellm_model = _RESPONSES + model.removeprefix("openai/")
    params: dict[str, Any] = {"model": litellm_model}
    key_env = API_KEY_ENV.get(model.split("/", 1)[0])
    if key_env:
        params["api_key"] = f"os.environ/{key_env}"
    return {
        "model_name": model,
        "litellm_params": params,
        "model_info": {
            "deferred_tools": deferred_tools_mode(family),
            "supports_tool_search": family != "other",
        },
    }


def build_litellm_config(cfg: SwitchboardConfig) -> dict[str, Any]:
    models = list(dict.fromkeys(cfg.router.tiers[t] for t in TIER_ORDER if t in cfg.router.tiers))
    if not models:
        raise ValueError("router.tiers is empty: configure at least one tier model")
    return {
        "model_list": [_deployment(m) for m in models],
        "litellm_settings": {
            "callbacks": [HOOK_PATH],
            "drop_params": False,
            "turn_off_message_logging": True,
            "request_correlation_in_logs": True,
        },
    }


def write_litellm_config(cfg: SwitchboardConfig, path: Path) -> None:
    path.write_text(yaml.safe_dump(build_litellm_config(cfg), sort_keys=False))
