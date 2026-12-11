"""Enforce the tests/ layout convention (see README): area folders, unique names, one conftest."""

from collections import Counter
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def test_no_init_files_in_tests() -> None:
    assert list(TESTS.rglob("__init__.py")) == []


def test_only_root_conftest() -> None:
    assert [p.relative_to(TESTS) for p in TESTS.rglob("conftest.py")] == [Path("conftest.py")]


def test_test_file_basenames_unique() -> None:
    counts = Counter(p.name for p in TESTS.rglob("*.py"))
    assert [name for name, n in counts.items() if n > 1] == []
