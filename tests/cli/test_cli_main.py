import pytest

from leastctx.cli import main


def test_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        main([])
