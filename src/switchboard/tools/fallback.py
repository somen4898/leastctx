"""Experimental. Lexical BM25 search_tools/call_tool fallback; recall@5 is 0.43 on the frozen
fixture against the 0.95 design target, and the comparison against LiteLLM's deferred_tools
emulate mode has not been run. Opt-in only; the gateway does not execute
search_tools/call_tool.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from switchboard.core.types import ToolDef
from switchboard.tools.bm25 import BM25Index
from switchboard.tools.convert import tool_name
from switchboard.tools.selector import CALL_TOOL, SEARCH_TOOLS

_MAX_LIMIT = 10

SEARCH_TOOLS_DEF: ToolDef = {
    "name": SEARCH_TOOLS,
    "description": "Search the available tools by keyword and return their full definitions.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What capability you need"},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_LIMIT,
                "description": "Maximum number of tools to return",
            },
        },
        "required": ["query"],
    },
}

CALL_TOOL_DEF: ToolDef = {
    "name": CALL_TOOL,
    "description": "Call a tool found with search_tools by name.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Exact name of the tool to call"},
            "arguments": {"type": "object", "description": "Arguments matching the tool's schema"},
        },
        "required": ["name", "arguments"],
    },
}


class UnknownToolError(KeyError):
    def __str__(self) -> str:
        return str(self.args[0])


class FallbackToolset:
    def __init__(self, tools: Sequence[ToolDef]) -> None:
        self._by_name = {tool_name(tool): tool for tool in tools}
        self._index = BM25Index(tools)

    def search(self, query: str, limit: int = 5) -> list[ToolDef]:
        limit = max(1, min(limit, _MAX_LIMIT))
        return [self._by_name[name] for name in self._index.search(query, limit)]

    def resolve_call(self, args: Mapping[str, Any]) -> tuple[ToolDef, dict[str, Any]]:
        name = args.get("name")
        if not isinstance(name, str):
            raise ValueError("call_tool requires a string 'name'")
        arguments = args.get("arguments")
        if not isinstance(arguments, Mapping):
            raise ValueError("call_tool requires 'arguments' to be an object")
        tool = self._by_name.get(name)
        if tool is None:
            raise UnknownToolError(f"Unknown tool {name!r}; call {SEARCH_TOOLS} to find tools")
        return tool, dict(arguments)
