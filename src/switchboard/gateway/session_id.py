import hashlib
import json
from collections.abc import Mapping
from typing import Any

SESSION_HEADER = "x-switchboard-session"


def session_id_for(body: Mapping[str, Any], headers: Mapping[str, str]) -> str:
    for key, value in headers.items():
        if key.lower() == SESSION_HEADER and value:
            return value
    explicit = body.get("litellm_session_id")
    if explicit:
        return str(explicit)
    metadata = body.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("session_id"):
        return str(metadata["session_id"])

    messages = [m for m in body.get("messages") or [] if isinstance(m, Mapping)]
    system_contents = [_normalise(m.get("content")) for m in messages if m.get("role") == "system"]
    first_user = next(
        (_normalise(m.get("content")) for m in messages if m.get("role") == "user"), None
    )
    parts: list[Any] = [system_contents, first_user]
    if body.get("system"):
        parts.append(_normalise(body["system"]))
    payload = json.dumps(parts, sort_keys=True)
    return "d-" + hashlib.sha256(payload.encode()).hexdigest()[:32]


def _normalise(content: Any) -> Any:
    """Keep only type/text of content parts so moving cache_control doesn't change the id."""
    if not isinstance(content, list):
        return content
    return [
        {"type": p.get("type"), "text": p.get("text")} if isinstance(p, Mapping) else p
        for p in content
    ]
