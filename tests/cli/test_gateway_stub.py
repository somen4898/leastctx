import pytest

from switchboard.cli import main


def test_gateway_stub(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gateway"]) == 2
    assert "not implemented" in capsys.readouterr().err
