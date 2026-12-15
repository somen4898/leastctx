"""LiteLLM proxy config generated from withheld.yaml."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from gateway_fakes import FakeProvider, proxy_client

from withheld.config.schema import RouterConfig, WithheldConfig
from withheld.gateway.config_gen import (
    GATEWAY_ENV,
    HOOK_PATH,
    build_litellm_config,
    write_litellm_config,
)
from withheld.gateway.providers import deferred_tools_mode, search_family

TIERS = {
    "simple": "anthropic/claude-haiku-4-5",
    "medium": "openai/gpt-5.4-mini",
    "complex": "openai/gpt-5.4",
    "reasoning": "anthropic/claude-opus-4-5",
}


def _cfg(tiers: dict[str, str] | None = None) -> WithheldConfig:
    return WithheldConfig(router=RouterConfig(tiers=TIERS if tiers is None else tiers))


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("anthropic/claude-haiku-4-5", "anthropic"),
        ("anthropic/claude-opus-4-1", "other"),
        ("anthropic/claude-opus-4-5", "anthropic"),
        ("anthropic/claude-sonnet-4-5", "anthropic"),
        ("anthropic/claude-sonnet-4-5-20250929", "anthropic"),
        ("anthropic/claude-sonnet-4-20250514", "other"),
        ("anthropic/claude-opus-4", "other"),
        ("anthropic/claude-opus-5", "anthropic"),
        ("anthropic/claude-sonnet-5-1", "anthropic"),
        ("anthropic/claude-3-5-sonnet-20241022", "other"),
        ("anthropic/claude-3-haiku", "other"),
        ("anthropic/claude-3-7-sonnet-latest", "other"),
        ("openai/gpt-5.4", "openai"),
        ("openai/gpt-5.10", "openai"),
        ("openai/gpt-6", "openai"),
        ("openai/responses/gpt-5.4", "openai"),
        ("openai/gpt-5.3", "other"),
        ("openai/gpt-5", "other"),
        ("openai/gpt-4o", "other"),
        ("openai/o3", "other"),
        ("azure/gpt-5.4", "other"),
        ("gemini/gemini-3", "other"),
        ("gpt-5.4", "other"),
    ],
)
def test_family_detection(model: str, family: str) -> None:
    assert search_family(model) == family


def test_deferred_tools_modes() -> None:
    assert deferred_tools_mode("anthropic") == "passthrough"
    assert deferred_tools_mode("openai") == "native"
    assert deferred_tools_mode("other") == "drop"


def test_every_deployment_sets_deferred_tools() -> None:
    entries = build_litellm_config(_cfg())["model_list"]
    assert [e["model_name"] for e in entries] == list(TIERS.values())
    for entry in entries:
        family = search_family(entry["model_name"])
        assert entry["model_info"] == {
            "deferred_tools": deferred_tools_mode(family),
            "supports_tool_search": family != "other",
        }


def test_litellm_params() -> None:
    by_name = {
        e["model_name"]: e["litellm_params"] for e in build_litellm_config(_cfg())["model_list"]
    }
    assert by_name["anthropic/claude-haiku-4-5"] == {
        "model": "anthropic/claude-haiku-4-5",
        "api_key": "os.environ/ANTHROPIC_API_KEY",
    }
    assert by_name["openai/gpt-5.4"] == {
        "model": "openai/responses/gpt-5.4",
        "api_key": "os.environ/OPENAI_API_KEY",
    }


def test_responses_prefix_not_doubled_and_other_providers_untouched() -> None:
    cfg = _cfg({"simple": "openai/responses/gpt-5.4", "medium": "gemini/gemini-3"})
    by_name = {
        e["model_name"]: e["litellm_params"] for e in build_litellm_config(cfg)["model_list"]
    }
    assert by_name["openai/responses/gpt-5.4"]["model"] == "openai/responses/gpt-5.4"
    assert by_name["gemini/gemini-3"] == {
        "model": "gemini/gemini-3",
        "api_key": "os.environ/GEMINI_API_KEY",
    }


@pytest.mark.parametrize(
    ("model", "api_key"),
    [
        ("vertex_ai/gemini-2.5-pro", None),
        ("ollama/llama3", None),
        ("bedrock/anthropic.claude-3-haiku", None),
        ("anthropic/claude-sonnet-4-5", "os.environ/ANTHROPIC_API_KEY"),
        ("azure/gpt-5.4", "os.environ/AZURE_API_KEY"),
    ],
)
def test_api_key_only_for_known_providers(model: str, api_key: str | None) -> None:
    params = build_litellm_config(_cfg({"simple": model}))["model_list"][0]["litellm_params"]
    assert params.get("api_key") == api_key
    assert ("api_key" in params) == (api_key is not None)


def test_model_without_provider_prefix_raises() -> None:
    with pytest.raises(ValueError, match=r"router\.tiers: model 'gpt-5.4' needs a provider prefix"):
        build_litellm_config(_cfg({"simple": "gpt-5.4"}))


def test_distinct_models_in_tier_order() -> None:
    cfg = _cfg({"reasoning": "a/x", "simple": "b/y", "medium": "a/x", "complex": "c/z"})
    names = [e["model_name"] for e in build_litellm_config(cfg)["model_list"]]
    assert names == ["b/y", "a/x", "c/z"]


def test_no_auto_router_group() -> None:
    config = build_litellm_config(_cfg())
    assert not any("auto_router" in e["litellm_params"]["model"] for e in config["model_list"])
    assert not any("auto_router" in str(e) for e in config["model_list"])
    assert "router_settings" not in config


def test_message_logging_off_and_hook_registered() -> None:
    settings = build_litellm_config(_cfg())["litellm_settings"]
    assert settings == {
        "callbacks": [HOOK_PATH],
        "drop_params": False,
        "turn_off_message_logging": True,
        "request_correlation_in_logs": True,
    }
    assert HOOK_PATH == "withheld.gateway.entry.hook"
    assert GATEWAY_ENV == {
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOCAL_BLOG_POSTS": "True",
        "LITELLM_TELEMETRY_DISABLED": "True",
    }


def test_gateway_env_turns_off_litellm_telemetry_and_blog_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_blog_posts import GetBlogPosts
    from litellm.proxy.telemetry.settings import TelemetrySettings, env_policy

    for name, value in GATEWAY_ENV.items():
        monkeypatch.setenv(name, value)

    assert env_policy(TelemetrySettings()).locked_off

    def no_network(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("blog posts fetched over the network")

    monkeypatch.setattr(GetBlogPosts, "fetch_rss_feed", staticmethod(no_network))
    monkeypatch.setattr(GetBlogPosts, "_cached_posts", None)
    assert GetBlogPosts.get_blog_posts("https://example.invalid/rss") == (
        GetBlogPosts.load_local_blog_posts()
    )


def test_empty_tiers_raises() -> None:
    with pytest.raises(ValueError, match="tiers"):
        build_litellm_config(_cfg({}))


def test_written_yaml_loads_back(tmp_path: Path) -> None:
    path = tmp_path / "litellm.yaml"
    write_litellm_config(_cfg(), path)
    assert yaml.safe_load(path.read_text()) == build_litellm_config(_cfg())


def test_generated_config_boots_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    with FakeProvider() as provider:
        config: dict[str, Any] = copy.deepcopy(build_litellm_config(_cfg()))
        config["litellm_settings"]["callbacks"] = []  # hook module is exercised elsewhere
        for entry in config["model_list"]:
            entry["litellm_params"]["api_base"] = provider.base_url
        with proxy_client(config, tmp_path, monkeypatch) as client:
            resp = client.get("/v1/models")
    assert resp.status_code == 200, resp.text
    assert {m["id"] for m in resp.json()["data"]} >= set(TIERS.values())
