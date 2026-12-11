"""Fake provider HTTP server and LiteLLM proxy harness for gateway tests."""

from __future__ import annotations

import importlib
import json
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

USAGE_ANTHROPIC = {
    "input_tokens": 11,
    "output_tokens": 7,
    "cache_read_input_tokens": 3,
    "cache_creation_input_tokens": 5,
}


def wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll `predicate` every 20ms until true or `timeout` seconds pass; returns its last value."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


_CALLBACK_LISTS = (
    "callbacks",
    "input_callback",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
)


@dataclass
class RecordedRequest:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


def anthropic_reply(model: str) -> dict[str, Any]:
    return {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": dict(USAGE_ANTHROPIC),
    }


def openai_chat_reply(model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": {"cached_tokens": 3},
        },
    }


def openai_responses_reply(model: str) -> dict[str, Any]:
    return {
        "id": "resp_fake",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": model,
        "output": [
            {
                "type": "message",
                "id": "msg_fake",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "total_tokens": 18,
            "input_tokens_details": {"cached_tokens": 3},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _sse(events: list[tuple[str | None, dict[str, Any]]]) -> bytes:
    out = ""
    for name, data in events:
        if name:
            out += f"event: {name}\n"
        out += f"data: {json.dumps(data)}\n\n"
    return out.encode()


def anthropic_stream(model: str) -> bytes:
    start = anthropic_reply(model)
    start["content"] = []
    start["stop_reason"] = None
    start["usage"] = {**USAGE_ANTHROPIC, "output_tokens": 1}
    return _sse(
        [
            ("message_start", {"type": "message_start", "message": start}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "ok"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 7},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


def openai_chat_stream(model: str) -> bytes:
    def chunk(delta: dict[str, Any], finish: str | None, **extra: Any) -> dict[str, Any]:
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **extra,
        }

    usage = openai_chat_reply(model)["usage"]
    events: list[tuple[str | None, dict[str, Any]]] = [
        (None, chunk({"role": "assistant", "content": ""}, None)),
        (None, chunk({"content": "ok"}, None)),
        (None, chunk({}, "stop", usage=usage)),
    ]
    return _sse(events) + b"data: [DONE]\n\n"


class FakeProvider:
    """Records every request; answers with canned Anthropic/OpenAI shapes."""

    def __init__(self) -> None:
        self.requests: list[RecordedRequest] = []
        self.reply_with: dict[str, Any] | None = None
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body: dict[str, Any] = json.loads(raw or b"{}")
                provider.requests.append(
                    RecordedRequest(
                        self.path, {k.lower(): v for k, v in self.headers.items()}, body
                    )
                )
                model = str(body.get("model", "fake"))
                stream = bool(body.get("stream"))
                if self.path.endswith("/messages"):
                    reply, sse = anthropic_reply(model), anthropic_stream(model)
                elif self.path.endswith("/responses"):
                    if stream:  # streaming Responses is not implemented by this fake
                        self._send(501, b'{"error": "fake: /responses streaming unsupported"}')
                        return
                    reply, sse = openai_responses_reply(model), b""
                elif self.path.endswith("/chat/completions"):
                    reply, sse = openai_chat_reply(model), openai_chat_stream(model)
                else:
                    self._send(404, b'{"error": "fake: unknown path"}')
                    return
                if provider.reply_with is not None:
                    reply, stream = provider.reply_with, False
                if stream and sse:
                    self._send(200, sse, "text/event-stream")
                else:
                    self._send(200, json.dumps(reply).encode())

            def _send(self, status: int, payload: bytes, ctype: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> FakeProvider:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._server.shutdown()
        self._server.server_close()


@contextmanager
def proxy_client(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """Boot the LiteLLM proxy app from `config` in-process (startup runs)."""
    with warnings.catch_warnings():
        # litellm declares TypedDicts with ReadOnly items; pydantic warns once per class.
        warnings.filterwarnings(
            "ignore", message=r".*using the `ReadOnly` qualifier", category=UserWarning
        )
        import litellm

        path = tmp_path / "litellm_config.yaml"
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setenv("CONFIG_FILE_PATH", str(path))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test-master")
        import litellm.proxy.proxy_server as proxy_server

        proxy_server = importlib.reload(proxy_server)
        # LiteLLM de-duplicates custom loggers by class across these lists, so a hook left over
        # from an earlier test would shadow the new one.
        saved = {name: list(getattr(litellm, name)) for name in _CALLBACK_LISTS}
        try:
            with TestClient(proxy_server.app) as client:
                client.headers["Authorization"] = "Bearer sk-test-master"
                yield client
        finally:
            for name, items in saved.items():
                setattr(litellm, name, items)
