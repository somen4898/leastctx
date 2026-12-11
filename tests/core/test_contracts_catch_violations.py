"""The contracts must fail for implementations that break them.

Each case writes a plug-in test file the way a plug-in author would, runs it in a
sub-pytest, and checks exactly the expected contract test fails.
"""

import pytest

HEADER = """
from collections.abc import Mapping, Sequence
from typing import Any
import socket
import pytest
from leastctx.core import (
    Change, ChatRequest, MinimizerBlocked, ModelChoice, Session, ToolPlan, value_hash,
)
from leastctx.core.contracts import MinimizerContract, RouterContract, ToolSelectorContract
"""

CASES = {
    "router_ignores_pin": (
        """
class Impl:
    def pick(self, request, session):
        return ModelChoice(str(request.body["model"]), None, "ignores pin", False)

class TestImpl(RouterContract):
    @pytest.fixture
    def router(self):
        return Impl()
""",
        "test_respects_pin_mid_tool_chain",
    ),
    "router_calls_network": (
        """
class Impl:
    def pick(self, request, session):
        socket.create_connection(("example.com", 443), timeout=1)

class TestImpl(RouterContract):
    @pytest.fixture
    def router(self):
        return Impl()
""",
        "test_same_input_same_output",
    ),
    "router_unknown_model": (
        """
class Impl:
    def pick(self, request, session):
        return session.pin or ModelChoice("rogue-model", None, "x", False)

class TestImpl(RouterContract):
    @pytest.fixture
    def router(self):
        return Impl()
""",
        "test_returns_only_allowed_models",
    ),
    "selector_hides_tools": (
        """
class Impl:
    def plan(self, tools, provider, session):
        return ToolPlan("native", tuple(t["name"] for t in tools[:1]), ())

class TestImpl(ToolSelectorContract):
    @pytest.fixture
    def selector(self):
        return Impl()
""",
        "test_every_tool_reachable",
    ),
    "selector_unstable": (
        """
class Impl:
    calls = 0
    def plan(self, tools, provider, session):
        Impl.calls += 1
        names = tuple(t["name"] for t in tools)
        return ToolPlan("native", ("search_tools", str(Impl.calls)), names)

class TestImpl(ToolSelectorContract):
    @pytest.fixture
    def selector(self):
        return Impl()
""",
        "test_visible_list_identical_every_turn",
    ),
    "minimizer_silent_removal": (
        """
class Impl:
    def minimize(self, tool_def, args, trust):
        return {k: v for k, v in args.items() if k in ("to", "query")}, []

class TestImpl(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return Impl()
""",
        "test_every_change_audited",
    ),
    "minimizer_leaks_raw_value": (
        """
class Impl:
    def minimize(self, tool_def, args, trust):
        k = next(iter(args))
        raw = str(args[k])
        return dict(args), [Change("/" + k, raw, "keep", "t", value_hash(raw, b"s"))]

class TestImpl(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return Impl()
""",
        "test_raw_values_never_in_audit",
    ),
    "minimizer_adds_data": (
        """
class Impl:
    def minimize(self, tool_def, args, trust):
        return {**args, "subject": "x" * 500}, []

class TestImpl(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return Impl()
""",
        "test_never_adds_data",
    ),
    "minimizer_blocked_leaks_value": (
        """
class Impl:
    def minimize(self, tool_def, args, trust):
        k = next(iter(args))
        raise MinimizerBlocked("/" + k, "found " + str(args[k]))

class TestImpl(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return Impl()
""",
        "test_blocked_message_has_no_raw_value",
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_contract_catches_violation(pytester: pytest.Pytester, name: str) -> None:
    source, expected_failure = CASES[name]
    pytester.makepyfile(HEADER + source)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider")
    failed = {
        r.split("::")[2].split(" ")[0].split("[")[0]
        for r in result.outlines
        if r.startswith("FAILED")
    }
    assert expected_failure in failed, result.stdout.str()
