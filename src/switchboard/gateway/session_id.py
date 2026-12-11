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

    messages = body.get("messages") or []
    system_contents = [m.get("content") for m in messages if m.get("role") == "system"]
    first_user = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    payload = json.dumps([system_contents, first_user], sort_keys=True)
    return "d-" + hashlib.sha256(payload.encode()).hexdigest()[:32]
