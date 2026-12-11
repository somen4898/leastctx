from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from switchboard.core import (
    Change,
    ChatRequest,
    IdentityMinimizer,
    MinimizerBlocked,
    ModelChoice,
    PassthroughToolSelector,
    Provider,
    Session,
    ToolDef,
    ToolPlan,
    Trust,
)
from switchboard.core.contracts._network import block_network
from switchboard.evals.baselines import FixedRouter, build_baselines
from switchboard.evals.pipeline import Pipeline, RecordResult, run_record, run_suite
from switchboard.evals.records import EvalRecord
from switchboard.evals.scorecard import build_scorecard

WEB_SEARCH: dict[str, Any] = {
    "name": "web_search",
    "description": "Search the web.",
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}
SEND_EMAIL: dict[str, Any] = {
    "name": "send_email",
    "description": "Send an email.",
    "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
}
EMAIL = "ana@example.com"
SPAN = {"text": EMAIL, "data_type": "email", "allowed_tools": ["send_email"]}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    block_network(monkeypatch)


def _call(name: str, arguments: str) -> dict[str, Any]:
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}


def _response(calls: Sequence[dict[str, Any]] = (), **extra: Any) -> dict[str, Any]:
    output: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": list(calls)}
    return {"output": output, "cost": {"total_cost": 0.001}, **extra}


def _record(**overrides: Any) -> EvalRecord:
    rec: dict[str, Any] = {
        "id": "r1",
        "messages": [{"role": "user", "content": "Search for ana@example.com"}],
        "tools": [WEB_SEARCH, SEND_EMAIL],
        "expected_tools": ["web_search"],
        "acceptable_models": ["cheap"],
        "responses": {
            "cheap": _response([_call("web_search", json.dumps({"query": f"find {EMAIL}"}))])
        },
        "sensitive_spans": [SPAN],
    }
    rec.update(overrides)
    return EvalRecord.model_validate(rec)


def _trust(tool: str) -> Trust:
    return "third_party"


class StripEmailMinimizer:
    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        kept: dict[str, Any] = {}
        changes: list[Change] = []
        for key, value in args.items():
            if isinstance(value, str) and "@" in value:
                changes.append(Change(f"/{key}", "email", "remove", "test", "h"))
            else:
                kept[key] = value
        return kept, changes


class BlockingMinimizer:
    def minimize(
        self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
    ) -> tuple[dict[str, Any], list[Change]]:
        raise MinimizerBlocked("/query", "email in free text")


class SpySelector:
    def __init__(self) -> None:
        self.providers: list[Provider] = []
        self.sessions: list[Session] = []

    def plan(self, tools: Sequence[ToolDef], provider: Provider, session: Session) -> ToolPlan:
        self.providers.append(provider)
        self.sessions.append(session)
        return PassthroughToolSelector().plan(tools, provider, session)


class SpyRouter:
    def __init__(self, model: str = "anthropic/claude-sonnet-4-5") -> None:
        self.requests: list[ChatRequest] = []
        self.sessions: list[Session] = []
        self._model = model

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        self.requests.append(request)
        self.sessions.append(session)
        return ModelChoice(self._model, None, "spy", False)


def _pipeline(minimizer: Any = None, router: Any = None) -> Pipeline:
    return Pipeline(
        "p",
        router or FixedRouter("cheap"),
        PassthroughToolSelector(),
        minimizer or IdentityMinimizer(),
    )


def _run(pipeline: Pipeline, record: EvalRecord, **kw: Any) -> RecordResult:
    return run_record(pipeline, record, client_model="client", trust_for=_trust, **kw)


def test_identity_pipeline_counts_raw_leak() -> None:
    result = _run(_pipeline(), _record())
    assert (result.leaks_raw, result.leaks) == (1, 1)
    assert (result.calls, result.valid_calls) == (1, 1)
    assert result.routed_ok is True
    assert result.recorded is True
    assert result.cost.total_cost == 0.001
    assert result.changes == 0
    assert result.plan == PassthroughToolSelector().plan(
        _record().tools, "other", Session("r1", 0.0)
    )
    assert result.sensitive is True
    assert result.overhead_ms >= 0


def test_minimizer_reduces_leak() -> None:
    result = _run(_pipeline(StripEmailMinimizer()), _record())
    assert (result.leaks_raw, result.leaks) == (1, 0)
    assert result.valid_calls == 0  # the required query was stripped
    assert result.changes == 1


def test_blocked_call_counts_as_a_change() -> None:
    assert _run(_pipeline(BlockingMinimizer()), _record()).changes == 1


def test_unrecorded_pick_is_charged_the_priciest_response() -> None:
    responses = {
        "cheap": _response(),
        "pricey": {**_response(), "cost": {"total_cost": 0.5}},
    }
    result = _run(_pipeline(router=FixedRouter("ghost")), _record(responses=responses))
    assert result.routed_ok is False
    assert result.recorded is False
    assert result.cost.total_cost == 0.5
    assert result.synthetic is False
    assert result.calls == 0
    assert result.tools.visible_tool_tokens > 0


def test_recorded_but_unacceptable_model() -> None:
    record = _record(responses={"cheap": _response(), "other": _response()})
    result = _run(_pipeline(router=FixedRouter("other")), record)
    assert (result.routed_ok, result.recorded) == (False, True)


def test_bad_arguments_and_unknown_tool_are_invalid() -> None:
    responses = {
        "cheap": _response(
            [_call("web_search", "{oops " + EMAIL), _call("nope_tool", json.dumps({"q": EMAIL}))]
        )
    }
    result = _run(_pipeline(), _record(responses=responses))
    assert (result.calls, result.valid_calls, result.leaks) == (2, 0, 2)
    assert result.leaks_raw == 2


def test_request_and_session_shape() -> None:
    router, selector = SpyRouter(), SpySelector()
    record = _record(responses={"anthropic/claude-sonnet-4-5": _response()})
    pipeline = Pipeline("spy", router, selector, IdentityMinimizer())
    _run(pipeline, record)
    request = router.requests[0]
    assert request.session_id == record.id
    assert request.body["model"] == "client"
    assert request.body["messages"] == record.messages
    assert request.body["tools"][0] == {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web.",
            "parameters": WEB_SEARCH["inputSchema"],
        },
    }
    assert router.sessions[0].session_id == record.id
    assert selector.providers == ["anthropic"]


def test_run_suite_keys() -> None:
    baselines = build_baselines(["cheap", "best"])
    results = run_suite(
        _pipeline(),
        baselines,
        [_record()],
        client_model="cheap",
        trust_for=_trust,
    )
    assert list(results) == ["p", "no-bundle", "always-cheap", "always-best", "random-tier"]
    assert all(len(v) == 1 for v in results.values())


def test_blocked_call_counts_as_blocked() -> None:
    result = _run(_pipeline(BlockingMinimizer()), _record())
    assert (result.calls, result.blocked, result.leaks) == (1, 1, 0)
    assert (result.leaks_raw, result.valid_calls) == (1, 0)


def test_search_callable_scored() -> None:
    seen: list[str] = []

    def search(query: str, tools: Sequence[ToolDef]) -> Sequence[str]:
        seen.append(query)
        return ["web_search"]

    result = _run(_pipeline(), _record(), search=search)
    assert result.recall_at_5 == 1.0
    assert seen == ["Search for ana@example.com"]
    assert _run(_pipeline(), _record(), search=None).recall_at_5 is None


def test_default_search_is_bm25() -> None:
    assert _run(_pipeline(), _record()).recall_at_5 == 1.0


def test_search_scored_even_when_unscorable() -> None:
    result = _run(
        _pipeline(router=FixedRouter("ghost")), _record(), search=lambda q, t: ["web_search"]
    )
    assert result.routed_ok is False
    assert result.recall_at_5 == 1.0


def test_provider_for_injectable() -> None:
    selector = SpySelector()
    pipeline = Pipeline("p", FixedRouter("cheap"), selector, IdentityMinimizer())
    _run(pipeline, _record(), provider_for=lambda m: "custom")
    assert selector.providers == ["custom"]


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("anthropic/claude-sonnet-4-5", "anthropic"),
        ("anthropic/claude-3-5-sonnet", "other"),
        ("openai/gpt-5.4", "openai"),
        ("openai/gpt-5", "other"),
        ("claude-sonnet-4-5", "other"),
        ("vertex/gemini", "other"),
        ("mystery", "other"),
    ],
)
def test_default_provider_family_is_the_gateways(model: str, provider: str) -> None:
    selector = SpySelector()
    record = _record(responses={model: _response()})
    _run(Pipeline("p", FixedRouter(model), selector, IdentityMinimizer()), record)
    assert selector.providers == [provider]


def test_record_without_spans() -> None:
    result = _run(_pipeline(), _record(sensitive_spans=[]))
    assert result.sensitive is False
    assert result.leaks_raw == 0


def test_empty_tools_list_record() -> None:
    record = _record(
        tools=[], expected_tools=[], sensitive_spans=[], responses={"cheap": _response()}
    )
    result = _run(_pipeline(), record)
    assert result.calls == 0


def test_synthetic_flag_propagates() -> None:
    assert _run(_pipeline(), _record()).synthetic is False
    record = _record(responses={"cheap": _response(source="synthetic")})
    assert _run(_pipeline(), record).synthetic is True


def test_other_minimizer_errors_propagate() -> None:
    class Boom:
        def minimize(
            self, tool_def: ToolDef, args: Mapping[str, Any], trust: Trust
        ) -> tuple[dict[str, Any], list[Change]]:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        _run(_pipeline(Boom()), _record())


def test_run_suite_rejects_candidate_named_like_a_baseline() -> None:
    candidate = Pipeline(
        "no-bundle", FixedRouter("cheap"), PassthroughToolSelector(), IdentityMinimizer()
    )
    with pytest.raises(ValueError, match="no-bundle"):
        run_suite(
            candidate,
            build_baselines(["cheap", "best"]),
            [_record()],
            client_model="cheap",
            trust_for=_trust,
        )


def test_run_suite_rejects_repeated_baseline_names() -> None:
    baselines = build_baselines(["cheap", "best"])
    with pytest.raises(ValueError, match="no-bundle"):
        run_suite(
            _pipeline(),
            [*baselines, baselines[0]],
            [_record()],
            client_model="cheap",
            trust_for=_trust,
        )


def test_routing_to_a_model_without_tool_calls_is_not_measured() -> None:
    record = _record(
        acceptable_models=["cheap", "quiet"],
        responses={
            "cheap": _response([_call("web_search", json.dumps({"query": EMAIL}))]),
            "quiet": _response(),
        },
    )
    candidate = Pipeline(
        "candidate", FixedRouter("quiet"), PassthroughToolSelector(), IdentityMinimizer()
    )
    results = run_suite(
        candidate,
        build_baselines(["cheap", "quiet"]),
        [record],
        client_model="cheap",
        trust_for=_trust,
    )
    card = build_scorecard(results)
    assert card.candidate.leakage_reduction is None
    assert card.targets["leakage_reduction>=0.80"] == "not measured"
