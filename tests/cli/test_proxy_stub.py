import pytest

from switchboard.cli import main


def test_proxy_stub(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["proxy"]) == 2
    assert "not implemented" in capsys.readouterr().err
