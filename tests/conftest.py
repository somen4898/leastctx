"""Shared fixtures for all test areas. The only conftest.py in tests/."""

import os
import time
from collections.abc import Callable

import pytest

# litellm must never fetch its remote price map during tests.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

pytest_plugins = ["pytester"]


@pytest.fixture
def best_time() -> Callable[[Callable[[], object]], float]:
    """Fastest of five runs of a callable, in seconds: one slow run on a busy machine is noise."""

    def measure(fn: Callable[[], object]) -> float:
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - start)
        return best

    return measure
