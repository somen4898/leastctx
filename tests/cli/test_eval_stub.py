import pytest

from switchboard.cli import main


def test_eval_stub(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval"]) == 2
    assert "not implemented" in capsys.readouterr().err
