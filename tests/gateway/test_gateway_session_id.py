from typing import Any

from switchboard.gateway.session_id import SESSION_HEADER, session_id_for


def _body(user: str, *more: str) -> dict[str, Any]:
    messages = [{"role": "system", "content": "be helpful"}, {"role": "user", "content": user}]
    for text in more:
        messages.append({"role": "assistant", "content": text})
    return {"messages": messages}


def test_header_wins() -> None:
    body = {"litellm_session_id": "body-id", "metadata": {"session_id": "meta-id"}}
    assert session_id_for(body, {"X-Switchboard-Session": "hdr"}) == "hdr"
    assert session_id_for(body, {SESSION_HEADER: "hdr2"}) == "hdr2"


def test_body_session_id() -> None:
    assert session_id_for({"litellm_session_id": "body-id"}, {}) == "body-id"
    assert session_id_for({"metadata": {"session_id": "meta-id"}}, {}) == "meta-id"
    body = {"litellm_session_id": "", "metadata": {"session_id": "meta-id"}}
    assert session_id_for(body, {SESSION_HEADER: ""}) == "meta-id"


def test_derived_stable_across_turns() -> None:
    first = session_id_for(_body("hello"), {})
    later = session_id_for(_body("hello", "hi", "more"), {})
    assert first == later
    assert first.startswith("d-") and len(first) == 34


def test_derived_differs_between_conversations() -> None:
    assert session_id_for(_body("hello"), {}) != session_id_for(_body("goodbye"), {})
    assert session_id_for({"messages": []}, {}).startswith("d-")
