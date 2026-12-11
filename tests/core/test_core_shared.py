import json
import stat
import time
from pathlib import Path

from switchboard.core import (
    SENSITIVE_DATA_TYPES,
    ChatRequest,
    InMemorySessionStore,
    JsonlTraceSink,
    MinimizerBlocked,
    TraceEvent,
    load_salt,
    value_hash,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_session_survives_activity_within_an_hour() -> None:
    clock = FakeClock()
    store = InMemorySessionStore(clock=clock)
    session = store.get("a")
    session.extra["marker"] = 1
    for _ in range(3):
        clock.now += 59 * 60
        assert store.get("a").extra == {"marker": 1}


def test_session_expires_after_60_minutes_idle() -> None:
    clock = FakeClock()
    store = InMemorySessionStore(clock=clock)
    store.get("a").extra["marker"] = 1
    clock.now += 60 * 60
    assert store.get("a").extra == {}


def test_expiry_only_affects_idle_sessions() -> None:
    clock = FakeClock()
    store = InMemorySessionStore(clock=clock)
    store.get("old").extra["m"] = 1
    clock.now += 30 * 60
    store.get("fresh").extra["m"] = 1
    clock.now += 30 * 60
    assert store.get("fresh").extra == {"m": 1}
    assert store.get("old").extra == {}


def test_size_cap_evicts_least_recently_used() -> None:
    clock = FakeClock()
    store = InMemorySessionStore(max_size=3, clock=clock)
    for sid in ("a", "b", "c"):
        clock.now += 1
        store.get(sid).extra["m"] = 1
    clock.now += 1
    store.get("a")  # a is now most recent; b is least recently used
    clock.now += 1
    store.get("d")
    assert len(store) == 3
    assert store.get("a").extra == {"m": 1}
    assert store.get("c").extra == {"m": 1}
    assert store.get("b").extra == {}


def test_default_cap_is_10000() -> None:
    store = InMemorySessionStore()
    for i in range(10_050):
        store.get(f"s{i}")
    assert len(store) == 10_000


def test_20k_distinct_ids_are_fast() -> None:
    store = InMemorySessionStore()
    start = time.perf_counter()
    for i in range(20_000):
        store.get(f"s{i}")
    assert time.perf_counter() - start < 0.5


def test_sessions_are_independent() -> None:
    store = InMemorySessionStore()
    store.get("a").extra["x"] = 1
    assert store.get("b").extra == {}


def test_salt_created_once_and_private(tmp_path: Path) -> None:
    salt = load_salt(tmp_path)
    assert len(salt) == 32
    assert load_salt(tmp_path) == salt
    assert stat.S_IMODE((tmp_path / "salt").stat().st_mode) == 0o600


def test_value_hash_is_keyed_and_hides_value() -> None:
    h = value_hash("ana@example.com", b"salt-a")
    assert len(h) == 64
    assert "ana" not in h
    assert h == value_hash("ana@example.com", b"salt-a")
    assert h != value_hash("ana@example.com", b"salt-b")


def test_jsonl_trace_sink_appends_events(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "t.jsonl"
    sink = JsonlTraceSink(path)
    sink.emit(TraceEvent.now("s1", "router", {"model": "m"}))
    sink.emit(TraceEvent("s1", "minimizer", 123, {"changes": 0}))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["stage"] for e in lines] == ["router", "minimizer"]
    assert lines[1] == {
        "session_id": "s1",
        "stage": "minimizer",
        "timestamp": 123,
        "payload": {"changes": 0},
    }
    assert lines[0]["timestamp"] > 10**18


def _req(*messages: dict[str, object]) -> ChatRequest:
    return ChatRequest("s", {"model": "m", "messages": list(messages)})


TOOL_RESULT = {"type": "tool_result", "tool_use_id": "t1", "content": "18C"}


def test_text_only_user_message_is_new_turn() -> None:
    assert _req({"role": "user", "content": "hi"}).is_new_user_turn


def test_openai_content_list_is_new_turn() -> None:
    blocks = [
        {"type": "text", "text": "what is in this picture?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
    assert _req({"role": "user", "content": blocks}).is_new_user_turn


def test_tool_result_only_is_not_new_turn() -> None:
    assert not _req({"role": "user", "content": [TOOL_RESULT]}).is_new_user_turn


def test_tool_result_plus_text_is_not_new_turn() -> None:
    blocks = [TOOL_RESULT, {"type": "text", "text": "now book it"}]
    assert not _req({"role": "user", "content": blocks}).is_new_user_turn


def test_tool_role_and_empty_are_not_new_turn() -> None:
    assert not _req({"role": "tool", "tool_call_id": "c1", "content": "18C"}).is_new_user_turn
    assert not _req().is_new_user_turn


def test_minimizer_blocked_message() -> None:
    err = MinimizerBlocked("/query", "contains an email for a third-party tool")
    assert err.field_path == "/query"
    assert "/query" in str(err)
    assert "third-party" in str(err)


def test_sensitive_data_type_vocabulary() -> None:
    assert set(SENSITIVE_DATA_TYPES) == {
        "email",
        "phone",
        "credit_card",
        "us_ssn",
        "secret",
        "street_address",
        "date_of_birth",
        "ip_address",
        "url",
        "person_name",
        "undeclared",
    }
