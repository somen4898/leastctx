import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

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
    assert main(["wrap", str(p), "--command", "/bin/sb"]) == 2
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
