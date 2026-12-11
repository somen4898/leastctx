import argparse
import shutil
import sys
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
    assert not (tmp_path / ".switchboard-litellm.yaml").exists()


def test_missing_config_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    code = main(["gateway", "--config", str(tmp_path / "nope.yaml")])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_bad_yaml_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    cfg = _write(tmp_path, "router: [unclosed\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_invalid_schema_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    cfg = _write(tmp_path, "router: 5\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1


def test_empty_tiers_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    cfg = _write(tmp_path, "router:\n  tiers: {}\n")
    assert main(["gateway", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert "tiers" in err
    assert len(err.splitlines()) == 1


def test_bare_tier_model_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    cfg = _write(tmp_path, "router:\n  tiers:\n    simple: gpt-5.4\n")
    assert main(["gateway", "--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard gateway: ")
    assert "needs a provider prefix" in err
    assert len(err.splitlines()) == 1


def test_run_execs_litellm_with_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "/opt/bin/litellm")
    cfg = _write(tmp_path, VALID)
    fake = FakeExec()
    args = _args("--config", "switchboard.yaml", "--trace", "sub/trace.jsonl", "--port", "4100")
    (tmp_path / "sub").mkdir()
    gateway_cmd.run(args, exec_fn=fake)

    generated = tmp_path / "sub" / ".switchboard-litellm.yaml"
    assert generated.exists()
    ((file, argv, env),) = fake.calls
    assert file == "/opt/bin/litellm"
    assert env["LITELLM_MASTER_KEY"] == "sk-test"
    assert argv == [
        "litellm", "--config", str(generated), "--host", "127.0.0.1", "--port", "4100",
    ]  # fmt: skip
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert Path(env["SWITCHBOARD_CONFIG"]).is_absolute()
    assert env["SWITCHBOARD_CONFIG"] == str(cfg)
    assert env["SWITCHBOARD_TRACE"] == str(tmp_path / "sub" / "trace.jsonl")


@pytest.mark.parametrize("key", [None, ""])
def test_missing_master_key_exit_2(
    key: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", key)
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "/opt/bin/litellm")
    fake = FakeExec()
    cfg = _write(tmp_path, VALID)
    code = gateway_cmd.run(
        _args("--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")), exec_fn=fake
    )
    assert code == 2
    assert capsys.readouterr().err == (
        "switchboard gateway: set LITELLM_MASTER_KEY (clients send it as their API key)\n"
    )
    assert fake.calls == []


def test_litellm_not_found_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    fake = FakeExec()
    cfg = _write(tmp_path, VALID)
    code = gateway_cmd.run(
        _args("--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")), exec_fn=fake
    )
    assert code == 2
    assert capsys.readouterr().err == (
        "switchboard gateway: litellm not found; "
        "install the gateway extra (pip install 'switchboard[gateway]')\n"
    )
    assert fake.calls == []


def test_litellm_found_next_to_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from switchboard.cli import gateway_cmd

    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "litellm").write_text("")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    fake = FakeExec()
    cfg = _write(tmp_path, VALID)
    gateway_cmd.run(_args("--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")), exec_fn=fake)
    assert fake.calls[0][0] == str(tmp_path / "bin" / "litellm")


def test_unknown_router_plugin_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "/opt/bin/litellm")
    cfg = _write(tmp_path, VALID + "plugins:\n  router: bogus-router\n")
    fake = FakeExec()
    code = gateway_cmd.run(
        _args("--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")), exec_fn=fake
    )
    err = capsys.readouterr().err
    assert code == 2
    assert fake.calls == []
    assert "bogus-router" in err
    assert err.startswith("switchboard gateway: ")
    assert len(err.splitlines()) == 1
    assert not (tmp_path / ".switchboard-litellm.yaml").exists()


def test_fallback_selector_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from switchboard.cli import gateway_cmd

    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "/opt/bin/litellm")
    cfg = _write(
        tmp_path,
        VALID + "plugins:\n  tool_selector: switchboard.tools.selector:FallbackToolSelector\n",
    )
    fake = FakeExec()
    gateway_cmd.run(_args("--config", str(cfg), "--trace", str(tmp_path / "t.jsonl")), exec_fn=fake)
    assert len(fake.calls) == 1
    assert capsys.readouterr().err == (
        "switchboard gateway: warning: the fallback tool selector is experimental and needs an "
        "MCP proxy that serves search_tools and call_tool; the gateway does not execute them\n"
    )


def test_help_names_tool_selector_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["gateway", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "plugins.tool_selector" in out
    assert "provider" in out
    assert "switchboard.tools.selector:FallbackToolSelector" in out
    assert "experimental" in out
