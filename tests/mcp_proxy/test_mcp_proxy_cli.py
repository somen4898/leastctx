import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from mcp_types.version import LATEST_HANDSHAKE_VERSION

from switchboard.cli import main

FAKES = Path(__file__).with_name("mcp_proxy_fakes.py")
ORIGINAL = '{"mcpServers": {"fs": {"command": "npx", "args": ["fs"]}}}\n'


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_cli_wrap_then_unwrap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    assert main(["wrap", str(p), "--command", "/bin/sb"]) == 0
    assert "fs" in capsys.readouterr().err
    assert p.read_text() != ORIGINAL
    assert main(["unwrap", str(p)]) == 0
    assert "fs" in capsys.readouterr().out
    assert p.read_text() == ORIGINAL


def test_cli_wrap_bad_file_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text("{")
    sb = tmp_path / "sb.yaml"
    sb.write_text("{}")
    assert main(["wrap", str(p), "--command", "/bin/sb", "--config", str(sb)]) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("switchboard wrap: ")
    assert p.read_text() == "{"


def test_cli_proxy_unknown_server_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    assert main(["proxy", "mcp", str(p), "--server", "nope"]) == 2
    assert capsys.readouterr().err.startswith("switchboard proxy mcp: ")


def test_cli_proxy_requires_server(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["proxy", "mcp", str(tmp_path / "mcp.json")])


def test_cli_does_not_import_fastmcp() -> None:
    code = "import sys, switchboard.cli; assert 'fastmcp' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.anyio
async def test_cli_proxy_over_stdio_end_to_end(tmp_path: Path) -> None:
    mcp_json = tmp_path / "mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"fake": {"command": sys.executable, "args": [str(FAKES)]}}})
    )
    cfg = tmp_path / "switchboard.yaml"
    cfg.write_text(
        json.dumps(
            {
                "plugins": {"minimizer": "mcp_proxy_fakes:BlankingMinimizer"},
                "tools": {"fake/echo": {"trust": "partner"}},
            }
        )
    )
    trace = tmp_path / "trace.jsonl"
    env = {k: v for k, v in os.environ.items()}
    env["PYTHONPATH"] = str(FAKES.parent)
    env["SWITCHBOARD_CONFIG_DIR"] = str(tmp_path / "cfgdir")
    transport = StdioTransport(
        command=sys.executable,
        args=[
            "-c",
            "import sys; from switchboard.cli import main; sys.exit(main())",
            "proxy",
            "mcp",
            str(mcp_json),
            "--server",
            "fake",
            "--config",
            str(cfg),
            "--trace",
            str(trace),
        ],
        env=env,
    )
    async with Client(transport) as client:
        result = await client.call_tool("echo", {"text": "a@b.co"})
        assert result.data["text"] == ""
        contents = await client.read_resource("res://notes/today")
        assert "milk" in str(contents)
    lines = trace.read_text().splitlines()
    assert len(lines) == 1
    assert "a@b.co" not in lines[0]
    event = json.loads(lines[0])
    assert "mcp_proxy.tool_call" in lines[0]
    assert event["payload"]["trust"] == "partner"


def test_cli_wrap_missing_config_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    rc = main(["wrap", str(p), "--command", "/bin/sb", "--config", str(tmp_path / "nope.yaml")])
    assert rc == 2
    assert "no such file" in capsys.readouterr().err
    assert p.read_text() == ORIGINAL


def test_cli_wrap_warns_without_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    assert main(["wrap", str(p), "--command", "/bin/sb"]) == 0
    assert (
        "warning: no --config; the default minimizer policy treats every tool as third_party"
        in capsys.readouterr().err
    )


def test_cli_wrap_warns_without_mcp_extra(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "fastmcp" else real(name, *a)
    )
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    assert main(["wrap", str(p), "--command", "/bin/sb"]) == 0
    assert "'mcp' extra" in capsys.readouterr().err


def test_cli_wrap_include_remote(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(json.dumps({"mcpServers": {"web": {"url": "http://127.0.0.1:9/mcp"}}}))
    assert main(["wrap", str(p), "--command", "/bin/sb"]) == 0
    assert "skipped: web (remote server" in capsys.readouterr().err
    assert main(["wrap", str(p), "--command", "/bin/sb", "--include-remote"]) == 0
    assert "wrapped: web" in capsys.readouterr().err


def test_cli_unwrap_reports_remaining_backup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "mcp.json"
    p.write_text(ORIGINAL)
    main(["wrap", str(p), "--command", "/bin/sb"])
    data = json.loads(p.read_text())
    del data["mcpServers"]["fs"]
    p.write_text(json.dumps(data))
    capsys.readouterr()
    assert main(["unwrap", str(p)]) == 0
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "backup remains at" in err
    assert "mcp.json.switchboard.json" in err


def test_cli_errors_are_single_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "mcp.json"
    p.write_text('{"mcpServers": {"a": 1,\n"b": ]}')
    sb = tmp_path / "sb.yaml"
    sb.write_text("{}")
    for argv in (["wrap", str(p), "--command", "/bin/sb", "--config", str(sb)], ["unwrap", str(p)]):
        assert main(argv) == 2
        assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_cli_proxy_stdout_is_pure_jsonrpc(tmp_path: Path) -> None:
    mcp_json = tmp_path / "mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"fake": {"command": sys.executable, "args": [str(FAKES)]}}})
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(FAKES.parent)
    env["SWITCHBOARD_CONFIG_DIR"] = str(tmp_path / "cfgdir")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from switchboard.cli import main; sys.exit(main())",
            "proxy",
            "mcp",
            str(mcp_json),
            "--server",
            "fake",
            "--trace",
            str(tmp_path / "trace.jsonl"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        text=True,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": LATEST_HANDSHAKE_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
        },
    }
    lines: list[str] = []
    try:
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if json.loads(line).get("id") == 1:
                break
        proc.stdin.close()
        lines += proc.stdout.read().splitlines()
        proc.wait(timeout=30)
    finally:
        proc.kill()
        proc.wait()
    assert any(json.loads(line).get("id") == 1 for line in lines)
    for line in lines:
        assert json.loads(line)["jsonrpc"] == "2.0"
