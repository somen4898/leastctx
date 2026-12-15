import pytest

from withheld.cli import main


def test_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        main([])
