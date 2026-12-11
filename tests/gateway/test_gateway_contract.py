"""End to end: generated LiteLLM config + our hook (via the entry module) + a fake provider."""

from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from gateway_fakes import FakeProvider, anthropic_reply, proxy_client, wait_for

from switchboard.config import load_config
from switchboard.gateway.config_gen import build_litellm_config

SESSION = "contract-session"
N_TOOLS = 25
SESSION_HEADER = {"x-switchboard-session": SESSION}


@pytest.fixture
def provider() -> Iterator[FakeProvider]:
    with FakeProvider() as p:
        yield p


@pytest.fixture
def trace_path(tmp_path: Path) -> Path:
    return tmp_path / "trace.jsonl"


@pytest.fixture
def client(
    provider: FakeProvider, tmp_path: Path, trace_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    cfg_path = tmp_path / "switchboard.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "router": {
                    "tiers": {
                        "simple": "anthropic/claude-haiku-4-5",
                        "complex": "anthropic/claude-sonnet-4-5",
                    }
                },
                "plugins": {"router": "tiered", "tool_selector": "provider"},
            }
        )
    )
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path / "sbconfig"))
    monkeypatch.setenv("SWITCHBOARD_CONFIG", str(cfg_path))
    monkeypatch.setenv("SWITCHBOARD_TRACE", str(trace_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-dummy")
    from switchboard.gateway import entry

    importlib.reload(entry)
    config = copy.deepcopy(build_litellm_config(load_config(cfg_path)))
    for deployment in config["model_list"]:
        deployment["litellm_params"]["api_base"] = provider.base_url
    with proxy_client(config, tmp_path, monkeypatch) as c:
        yield c


def _tools(n: int = N_TOOLS) -> list[dict[str, Any]]:
    return [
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


def _chat(client: TestClient, messages: list[dict[str, Any]], **extra: Any) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={"model": "anthropic/claude-haiku-4-5", "messages": messages, **extra},
        headers=SESSION_HEADER,
    )


def _user(text: str = "hi") -> dict[str, Any]:
    return {"role": "user", "content": text}


def _events(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    return [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]


def test_streaming_passes_through(client: TestClient, provider: FakeProvider) -> None:
    resp = _chat(client, [_user()], stream=True)
    assert resp.status_code == 200, resp.text
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in resp.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices")
    )
    assert text == "ok"
    assert resp.text.rstrip().endswith("data: [DONE]")
    assert provider.requests[0].body["stream"] is True


def test_tool_calls_pass_through(client: TestClient, provider: FakeProvider) -> None:
    reply = anthropic_reply("claude-haiku-4-5")
    reply["content"] = [{"type": "tool_use", "id": "toolu_1", "name": "tool_3", "input": {"a": 1}}]
    reply["stop_reason"] = "tool_use"
    provider.reply_with = reply
    resp = _chat(client, [_user()], tools=_tools())
    assert resp.status_code == 200, resp.text
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["id"] == "toolu_1"
    assert call["function"]["name"] == "tool_3"
    assert json.loads(call["function"]["arguments"]) == {"a": 1}


def test_cache_usage_unchanged(client: TestClient, provider: FakeProvider) -> None:
    reply = anthropic_reply("claude-haiku-4-5")
    reply["usage"] = {
        "input_tokens": 11,
        "output_tokens": 7,
        "cache_read_input_tokens": 1200,
        "cache_creation_input_tokens": 300,
    }
    provider.reply_with = reply
    usage = _chat(client, [_user()]).json()["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 1200
    assert usage["cache_creation_input_tokens"] == 300


def test_tool_search_settings_reach_provider(client: TestClient, provider: FakeProvider) -> None:
    assert _chat(client, [_user()], tools=_tools()).status_code == 200
    tools = provider.requests[0].body["tools"]
    assert tools[0]["type"] == "tool_search_tool_bm25_20251119"
    assert not tools[0].get("defer_loading")
    real = tools[1:]
    assert len(real) == N_TOOLS
    assert all(t["defer_loading"] is True for t in real)


def test_tools_byte_identical_at_provider(client: TestClient, provider: FakeProvider) -> None:
    tools = _tools()
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "tool_1", "arguments": "{}"},
    }
    turn1 = [_user("first question")]
    turn2 = [
        *turn1,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    ]
    turn3 = [*turn2, {"role": "assistant", "content": "done"}, _user("a new question")]
    for messages in (turn1, turn2, turn3):
        assert _chat(client, messages, tools=copy.deepcopy(tools)).status_code == 200
    sent = [json.dumps(r.body["tools"]) for r in provider.requests]
    assert len(sent) == 3
    assert sent[0] == sent[1] == sent[2]


def test_cost_trace_written(client: TestClient, trace_path: Path) -> None:
    assert _chat(client, [_user()], tools=_tools()).status_code == 200
    assert wait_for(lambda: any(e["stage"] == "gateway.cost" for e in _events(trace_path)))
    events = _events(trace_path)
    by_stage = {e["stage"]: e for e in events}
    assert {"gateway.route", "gateway.tools", "gateway.cost"} <= set(by_stage)
    cost = by_stage["gateway.cost"]
    assert cost["session_id"] == by_stage["gateway.route"]["session_id"]
    assert cost["session_id"].startswith("s-") and SESSION not in cost["session_id"]
    assert cost["payload"]["response_cost"] > 0
