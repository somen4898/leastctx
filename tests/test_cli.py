import pytest

from switchboard.cli import main


@pytest.mark.parametrize(
    "argv", [["eval"], ["proxy"], ["gateway"], ["wrap", "mcp.json"], ["unwrap", "mcp.json"]]
)
def test_subcommands_are_stubs(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 1
    assert "not implemented" in capsys.readouterr().err


def test_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        main([])
