"""Spike pre-call hook: sets model, session id and tool search, records what it saw."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

SEARCH_TOOLS: dict[str, dict[str, Any]] = {
    "anthropic": {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
    "openai": {"type": "tool_search"},
    # /v1/messages ingress to openai/azure: LiteLLM turns this named tool into a client tool_search.
    "messages_client": {
        "name": "ToolSearch",
        "description": "Search deferred tools",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
}


def _find_headers(data: dict[str, Any]) -> list[str]:
    """Paths inside `data` where an incoming `x-spike-probe` header is visible."""
    found: list[str] = []
    for outer in ("proxy_server_request", "metadata", "litellm_metadata"):
        container = data.get(outer)
        if not isinstance(container, dict):
            continue
        for key, value in container.items():
            if (
                key == "headers"
                and isinstance(value, dict)
                and any(str(k).lower() == "x-spike-probe" for k in value)
            ):
                found.append(f"data[{outer!r}]['headers']")
    return found


class SpikeHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict[str, Any]] = []

    async def async_pre_call_hook(
        self, user_api_key_dict: Any, cache: Any, data: dict[str, Any], call_type: str
    ) -> dict[str, Any]:
        self.seen.append(
            {
                "call_type": call_type,
                "data_keys": sorted(data),
                "header_paths": _find_headers(data),
                "incoming_tools": copy.deepcopy(data.get("tools")),
            }
        )
        data["model"] = os.environ["SPIKE_TARGET"]
        data["litellm_session_id"] = "s-spike"
        tools = data.get("tools")
        if tools:
            visible = int(os.environ.get("SPIKE_VISIBLE", "0"))
            search = SEARCH_TOOLS.get(os.environ.get("SPIKE_SEARCH", ""))
            # Search tool FIRST: appending deferred tools later then only extends the array.
            out: list[dict[str, Any]] = [dict(search)] if search is not None else []
            for i, tool in enumerate(tools):
                tool = copy.deepcopy(tool)
                if i >= visible:
                    tool["defer_loading"] = True
                    if os.environ.get("SPIKE_KEEP_CACHE_CONTROL") != "1":
                        tool.pop("cache_control", None)
                out.append(tool)
            data["tools"] = out
        return data


class Recorder(CustomLogger):
    """Separate logger: records the standard logging payload of each successful call."""

    def __init__(self) -> None:
        super().__init__()
        self.logged: list[dict[str, Any]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        self.logged.append(kwargs["standard_logging_object"])


hook = SpikeHook()
recorder = Recorder()


def dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True)
