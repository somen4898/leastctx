"""Spike: can a LiteLLM pre-call hook set the model and tool search so it reaches the provider?"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import litellm
import pytest
from fastapi.testclient import TestClient
from gateway_fakes import FakeProvider, RecordedRequest, proxy_client
from gateway_spike_hook import hook, recorder

N_TOOLS = 25


@pytest.fixture
def provider() -> Iterator[FakeProvider]:
    with FakeProvider() as p:
        yield p


def _config(
    provider: FakeProvider,
    target: str,
    model_info: dict[str, Any],
) -> dict[str, Any]:
    api_base = provider.base_url + ("/v1" if target.startswith("openai/") else "")
    return {
        "model_list": [
            {
                "model_name": "switchboard",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": provider.base_url + "/v1",
                    "api_key": "sk-dummy",
                },
            },
            {
                "model_name": target,
                "litellm_params": {"model": target, "api_base": api_base, "api_key": "sk-dummy"},
                "model_info": model_info,
            },
        ],
        "litellm_settings": {
            "callbacks": ["gateway_spike_hook.hook", "gateway_spike_hook.recorder"],
            "drop_params": False,
            "turn_off_message_logging": True,
        },
    }


def _tools(n: int = N_TOOLS) -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"tool number {i}",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for i in range(n)
    ]
    tools[0]["cache_control"] = {"type": "ephemeral"}
    return tools


def _chat(client: TestClient, tools: list[dict[str, Any]]) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "switchboard",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
        },
        headers={"x-spike-probe": "1"},
    )


@pytest.fixture
def spike_env(monkeypatch: pytest.MonkeyPatch) -> None:
    hook.seen.clear()
    recorder.logged.clear()
    monkeypatch.setenv("SPIKE_VISIBLE", "0")


def _anthropic_setup(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("SPIKE_TARGET", "anthropic/claude-haiku-4-5")
    monkeypatch.setenv("SPIKE_SEARCH", "anthropic")
    return {"deferred_tools": "passthrough", "supports_tool_search": True}


def test_spike_anthropic_chat(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    info = _anthropic_setup(monkeypatch)
    cfg = _config(provider, "anthropic/claude-haiku-4-5", info)
    with proxy_client(cfg, tmp_path, monkeypatch) as client:
        resp = _chat(client, _tools())
    assert resp.status_code == 200, resp.text
    assert [r.path for r in provider.requests] == ["/v1/messages"]
    body = provider.requests[0].body
    assert body["model"] == "claude-haiku-4-5"
    tools = body["tools"]
    search = [t for t in tools if t.get("type") == "tool_search_tool_bm25_20251119"]
    assert len(search) == 1 and not search[0].get("defer_loading")
    real = [t for t in tools if t is not search[0]]
    assert len(real) == N_TOOLS
    assert all(t["defer_loading"] is True for t in real)
    assert not any("cache_control" in t for t in real)


def test_spike_openai_chat_unbridged_documented(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    """Plain openai/ model at a non-OpenAI api_base stays on chat completions, tool_search verbatim.

    The real OpenAI chat endpoint has no tool_search, so use `openai/responses/<model>` instead.
    """
    monkeypatch.setenv("SPIKE_TARGET", "openai/gpt-5.4")
    monkeypatch.setenv("SPIKE_SEARCH", "openai")
    info = {"deferred_tools": "native", "supports_tool_search": True}
    with proxy_client(_config(provider, "openai/gpt-5.4", info), tmp_path, monkeypatch) as client:
        resp = _chat(client, _tools())
    assert resp.status_code == 200, resp.text
    assert [r.path for r in provider.requests] == ["/v1/chat/completions"]
    body = provider.requests[0].body
    assert body["model"] == "gpt-5.4"
    assert body["tools"][0] == {"type": "tool_search"}
    real = [t for t in body["tools"] if t["type"] == "function"]
    assert len(real) == N_TOOLS
    assert all(t["defer_loading"] is True for t in real)


def test_spike_openai_chat(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    target = "openai/responses/gpt-5.4"
    monkeypatch.setenv("SPIKE_TARGET", target)
    monkeypatch.setenv("SPIKE_SEARCH", "openai")
    info = {"deferred_tools": "native", "supports_tool_search": True}
    with proxy_client(_config(provider, target, info), tmp_path, monkeypatch) as client:
        resp = _chat(client, _tools())
    assert resp.status_code == 200, resp.text
    assert resp.json()["choices"][0]["message"]["content"] == "ok"
    assert [r.path for r in provider.requests] == ["/v1/responses"]
    body = provider.requests[0].body
    assert body["model"] == "gpt-5.4"
    search = [t for t in body["tools"] if t["type"] == "tool_search"]
    assert search == [{"type": "tool_search"}]
    real = [t for t in body["tools"] if t["type"] == "function"]
    assert len(real) == N_TOOLS
    assert all(t["defer_loading"] is True for t in real)
    assert not any("cache_control" in t for t in real)


def test_spike_cache_control_not_stripped_by_litellm(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    """Pins third-party behaviour: LiteLLM leaves cache_control on deferred tools.

    Expected to break on a LiteLLM upgrade; then re-check whether the renderer must strip it.
    """
    info = _anthropic_setup(monkeypatch)
    monkeypatch.setenv("SPIKE_KEEP_CACHE_CONTROL", "1")
    cfg = _config(provider, "anthropic/claude-haiku-4-5", info)
    with proxy_client(cfg, tmp_path, monkeypatch) as client:
        assert _chat(client, _tools()).status_code == 200
    first = provider.requests[0].body["tools"][1]  # tools[0] is the search tool
    assert first["defer_loading"] is True
    assert first["cache_control"] == {"type": "ephemeral"}


def test_spike_messages_ingress(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    monkeypatch.setenv("SPIKE_TARGET", "openai/gpt-5.4")
    monkeypatch.setenv("SPIKE_SEARCH", "messages_client")
    info = {"deferred_tools": "native", "supports_tool_search": True}
    tools = [
        {
            "name": f"tool_{i}",
            "description": f"tool number {i}",
            "input_schema": {"type": "object", "properties": {}},
        }
        for i in range(N_TOOLS)
    ]
    with proxy_client(_config(provider, "openai/gpt-5.4", info), tmp_path, monkeypatch) as client:
        resp = client.post(
            "/v1/messages",
            json={
                "model": "switchboard",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
            },
        )
    assert resp.status_code == 200, resp.text
    assert [r.path for r in provider.requests] == ["/v1/responses"]
    body = provider.requests[0].body
    assert body["model"] == "gpt-5.4"
    assert hook.seen[0]["call_type"] == "anthropic_messages"
    search = [t for t in body["tools"] if t["type"] == "tool_search"]
    assert len(search) == 1 and search[0]["execution"] == "client"
    real = [t for t in body["tools"] if t["type"] == "function"]
    assert len(real) == N_TOOLS
    assert all(t["defer_loading"] is True for t in real)


def _visible(req: RecordedRequest) -> list[dict[str, Any]]:
    return [t for t in req.body["tools"] if not t.get("defer_loading")]


def test_spike_append_deferred_keeps_visible(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    info = _anthropic_setup(monkeypatch)
    monkeypatch.setenv("SPIKE_VISIBLE", "2")
    tools = _tools()
    more = [*copy.deepcopy(tools), copy.deepcopy(tools[1])]
    more[-1]["function"]["name"] = "tool_extra"
    with proxy_client(
        _config(provider, "anthropic/claude-haiku-4-5", info), tmp_path, monkeypatch
    ) as client:
        assert _chat(client, tools).status_code == 200
        assert _chat(client, more).status_code == 200
    first, second = provider.requests
    assert len(_visible(first)) == 3  # two real tools plus the search tool
    assert json.dumps(_visible(first)) == json.dumps(_visible(second))
    # Search tool is first, so the second request's whole tools array extends the first's.
    assert first.body["tools"][0]["type"] == "tool_search_tool_bm25_20251119"
    n = len(first.body["tools"])
    assert json.dumps(second.body["tools"][:n]) == json.dumps(first.body["tools"])
    assert len(second.body["tools"]) == len(first.body["tools"]) + 1


def test_spike_headers_visible_in_hook(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    info = _anthropic_setup(monkeypatch)
    with proxy_client(
        _config(provider, "anthropic/claude-haiku-4-5", info), tmp_path, monkeypatch
    ) as client:
        assert _chat(client, _tools(1)).status_code == 200
    assert hook.seen[0]["call_type"] == "acompletion"
    assert hook.seen[0]["header_paths"] == [
        "data['proxy_server_request']['headers']",
        "data['metadata']['headers']",
    ]


def test_spike_session_id_reaches_logging(
    provider: FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spike_env: None
) -> None:
    info = _anthropic_setup(monkeypatch)
    # Without request_correlation_in_logs the standard logging payload's session_id stays "".
    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    cfg = _config(provider, "anthropic/claude-haiku-4-5", info)
    cfg["litellm_settings"]["request_correlation_in_logs"] = True
    with proxy_client(cfg, tmp_path, monkeypatch) as client:
        assert _chat(client, _tools(1)).status_code == 200
        deadline = time.monotonic() + 5
        while not recorder.logged and time.monotonic() < deadline:
            time.sleep(0.05)
    assert recorder.logged, "no success event reached the logger"
    logged = recorder.logged[0]
    assert logged["session_id"] == "s-spike"
    assert logged["cost_breakdown"] is not None
