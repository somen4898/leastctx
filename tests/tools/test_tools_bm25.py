from switchboard.core.types import ToolDef
from switchboard.tools.bm25 import BM25Index


def _tool(name: str, description: str, **props: str) -> ToolDef:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {p: {"type": "string", "description": d} for p, d in props.items()},
        },
    }


TOOLS = [
    _tool("send_email", "Send a message to a recipient", to="address"),
    _tool("get_weather", "Current forecast for a city", city="city name"),
    _tool("create_invoice", "Bill a customer", invoice_id="identifier"),
]


def test_bm25_ranks_matching_tool_first() -> None:
    assert BM25Index(TOOLS).search("email someone")[0] == "send_email"


def test_bm25_property_names_indexed() -> None:
    assert BM25Index(TOOLS).search("invoice_id") == ["create_invoice"]


def test_bm25_camel_case_split() -> None:
    index = BM25Index([_tool("getWeatherNow", "x"), _tool("other", "y")])
    assert index.search("weather") == ["getWeatherNow"]


def test_bm25_deterministic_ties() -> None:
    tools = [_tool(f"tool_{i}", "same words") for i in range(4)]
    assert BM25Index(tools).search("same") == ["tool_0", "tool_1", "tool_2", "tool_3"]


def test_bm25_empty_query_returns_first_k() -> None:
    assert BM25Index(TOOLS).search("", k=2) == ["send_email", "get_weather"]


def test_bm25_no_overlap_and_nonpositive_k() -> None:
    index = BM25Index(TOOLS)
    assert index.search("zebra") == []
    assert index.search("email", k=0) == []


def test_null_properties_and_non_dict_property_schema_do_not_raise() -> None:
    tools: list[ToolDef] = [
        {"name": "a_tool", "description": "alpha", "inputSchema": {"properties": None}},
        {"name": "b_tool", "description": "beta", "inputSchema": {"properties": {"x": "oops"}}},
    ]
    assert BM25Index(tools).search("alpha") == ["a_tool"]
