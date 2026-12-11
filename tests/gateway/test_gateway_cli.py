import argparse
from pathlib import Path

import pytest
import yaml

from switchboard.cli import _parser, main

VALID = """
router:
  tiers:
    simple: anthropic/claude-haiku-4-5
    complex: anthropic/claude-opus-4-5
"""


class FakeExec:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], dict[str, str]]] = []

    def __call__(self, file: str, argv: list[str], env: dict[str, str]) -> None:
        self.calls.append((file, argv, env))


def _args(*argv: str) -> argparse.Namespace:
    return _parser().parse_args(["gateway", *argv])


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "switchboard.yaml"
    path.write_text(text)
    return path


def test_write_config_only(tmp_path: Path) -> None:
    cfg = _write(tmp_path, VALID)
    out = tmp_path / "out.yaml"
    assert main(["gateway", "--config", str(cfg), "--write-config", str(out)]) == 0
    assert "model_list" in yaml.safe_load(out.read_text())


def test_missing_config_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["gateway", "--config", str(tmp_path / "nope.yaml")])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_bad_yaml_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write(tmp_path, "router: [unclosed\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_invalid_schema_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write(tmp_path, "router: 5\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_empty_tiers_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write(tmp_path, "router:\n  tiers: {}\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert "tiers" in err
    assert len(err.splitlines()) == 1


def test_run_execs_litellm_with_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.chdir(tmp_path)
    cfg = _write(tmp_path, VALID)
    fake = FakeExec()
    args = _args("--config", "switchboard.yaml", "--trace", "sub/trace.jsonl", "--port", "4100")
    (tmp_path / "sub").mkdir()
    gateway_cmd.run(args, exec_fn=fake)

    generated = tmp_path / "sub" / ".switchboard-litellm.yaml"
    assert generated.exists()
    ((file, argv, env),) = fake.calls
    assert file == "litellm"
    assert argv == [
        "litellm", "--config", str(generated), "--host", "127.0.0.1", "--port", "4100",
    ]  # fmt: skip
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert Path(env["SWITCHBOARD_CONFIG"]).is_absolute()
    assert env["SWITCHBOARD_CONFIG"] == str(cfg)
    assert env["SWITCHBOARD_TRACE"] == str(tmp_path / "sub" / "trace.jsonl")
