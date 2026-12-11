import pytest

from switchboard.cli import main


@pytest.mark.parametrize("command", ["wrap", "unwrap"])
def test_wrap_stubs(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([command, "mcp.json"]) == 2
    assert "not implemented" in capsys.readouterr().err
