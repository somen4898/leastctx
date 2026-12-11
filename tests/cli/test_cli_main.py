import pytest

from switchboard.cli import main


def test_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        main([])
