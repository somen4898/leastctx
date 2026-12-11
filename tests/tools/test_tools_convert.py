import pytest

from switchboard.core.types import ToolDef
from switchboard.tools.convert import openai_to_tooldef, tool_name, tooldef_to_openai

MCP_TOOL: ToolDef = {
    "name": "send_email",
    "description": "Send an email",
    "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
}


def test_roundtrip() -> None:
    assert openai_to_tooldef(tooldef_to_openai(MCP_TOOL)) == MCP_TOOL
    assert tooldef_to_openai(MCP_TOOL) == {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email",
            "parameters": MCP_TOOL["inputSchema"],
        },
    }


def test_defaults_for_missing_fields() -> None:
    tool = openai_to_tooldef({"type": "function", "function": {"name": "ping"}})
    assert tool == {
        "name": "ping",
        "description": "",
        "inputSchema": {"type": "object", "properties": {}},
    }


def test_tool_name_both_shapes() -> None:
    assert tool_name(MCP_TOOL) == "send_email"
    assert tool_name({"type": "function", "function": {"name": "ping"}}) == "ping"
    with pytest.raises(KeyError):
        tool_name({"type": "function"})
