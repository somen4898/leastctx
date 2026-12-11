from collections.abc import Mapping
from typing import Any

from switchboard.core.types import ToolDef


def openai_to_tooldef(tool: Mapping[str, Any]) -> ToolDef:
    function = tool["function"]
    return {
        "name": function["name"],
        "description": function.get("description", ""),
        "inputSchema": function.get("parameters", {"type": "object", "properties": {}}),
    }


def tooldef_to_openai(tool: ToolDef) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["inputSchema"],
        },
    }


def tool_name(tool: Mapping[str, Any]) -> str:
    if "name" in tool:
        return str(tool["name"])
    return str(tool["function"]["name"])
