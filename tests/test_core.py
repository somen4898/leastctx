import json
import stat
from pathlib import Path

from switchboard.core import InMemorySessionStore, JsonlTraceSink, TraceEvent, load_salt, value_hash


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
