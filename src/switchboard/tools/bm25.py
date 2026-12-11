import math
import re
from collections import Counter
from collections.abc import Sequence

from switchboard.core.types import ToolDef
from switchboard.tools.convert import tool_name

_K1 = 1.5
_B = 0.75
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _tokens(text: str) -> list[str]:
    return [_stem(token) for token in _TOKEN.findall(_CAMEL.sub(" ", text).lower())]


def _document(tool: ToolDef) -> list[str]:
    parts = [tool_name(tool), str(tool.get("description", ""))]
    properties = (tool.get("inputSchema") or {}).get("properties") or {}
    for prop, schema in properties.items():
        parts.append(prop)
        if isinstance(schema, dict):
            parts.append(str(schema.get("description", "")))
    return [token for part in parts for token in _tokens(part)]


class BM25Index:
    def __init__(self, tools: Sequence[ToolDef]) -> None:
        self._names = [tool_name(tool) for tool in tools]
        self._counts = [Counter(_document(tool)) for tool in tools]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._avg_length = sum(self._lengths) / len(tools) if tools else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self._counts:
            document_frequency.update(counts.keys())
        total = len(tools)
        self._idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def search(self, query: str, k: int = 5) -> list[str]:
        if k <= 0:
            return []
        terms = _tokens(query)
        if not terms:
            return self._names[:k]
        scored: list[tuple[float, int]] = []
        for index, counts in enumerate(self._counts):
            score = 0.0
            for term in terms:
                freq = counts.get(term, 0)
                if freq:
                    norm = 1 - _B + _B * self._lengths[index] / self._avg_length
                    score += self._idf[term] * freq * (_K1 + 1) / (freq + _K1 * norm)
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self._names[index] for _, index in scored[:k]]
