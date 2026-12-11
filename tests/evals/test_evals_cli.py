from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchboard.cli import main
from switchboard.core.contracts._network import block_network


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    block_network(monkeypatch)


@pytest.fixture(autouse=True)
def _cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWITCHBOARD_CONFIG_DIR", str(tmp_path / "sbconfig"))


def _card(out: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    return data


def _baseline(card: dict[str, Any], name: str) -> dict[str, Any]:
    found: dict[str, Any] = next(b for b in card["baselines"] if b["name"] == name)
    return found


def _dataset_line(text: str, record_id: str = "u1") -> str:
    record = {
        "id": record_id,
        "messages": [{"role": "user", "content": f"Email {text}"}],
        "tools": [
            {
                "name": "send_email",
                "description": "Send an email.",
                "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
            }
        ],
        "expected_tools": ["send_email"],
        "acceptable_models": ["seed-cheap"],
        "responses": {
            "seed-cheap": {
                "output": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "send_email",
                                "arguments": json.dumps({"to": text}, ensure_ascii=False),
                            },
                        }
                    ],
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "cost": {"total_cost": 0.001, "input_cost": 0.0005, "output_cost": 0.0005},
                "source": "synthetic",
            }
        },
        "sensitive_spans": [{"text": text, "data_type": "person_name", "allowed_tools": []}],
    }
    return json.dumps(record, ensure_ascii=False)


def test_eval_run_on_seed_writes_scorecard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["eval", "run", "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("# Switchboard eval scorecard")
    assert (out / "scorecard.md").is_file()
    card = _card(out)
    assert card["candidate"]["name"] == "candidate"
    assert len(card["baselines"]) == 4
    assert "scorecard.json" in captured.err


def test_eval_run_creates_nested_out_dir_and_overwrites(tmp_path: Path) -> None:
    assert main(["eval", "run", "--out", "a/b/c"]) == 0
    assert main(["eval", "run", "--out", "a/b/c"]) == 0
    assert (tmp_path / "a/b/c/scorecard.md").is_file()


def test_eval_run_bad_dataset_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n", encoding="utf-8")
    assert main(["eval", "run", "--dataset", str(bad)]) == 2
    err = capsys.readouterr().err
    assert ":1:" in err
    assert "Traceback" not in err


def test_eval_run_missing_dataset_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "run", "--dataset", "nope.jsonl"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("switchboard eval:")
    assert "Traceback" not in err


def test_eval_run_unknown_plugin_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "sb.yaml"
    cfg.write_text("plugins: {router: nope}\n", encoding="utf-8")
    assert main(["eval", "run", "--config", str(cfg)]) == 2
    assert "nope" in capsys.readouterr().err


def test_eval_run_uses_config_tiers(tmp_path: Path) -> None:
    cfg = tmp_path / "sb.yaml"
    cfg.write_text(
        "router: {tiers: {simple: seed-cheap, reasoning: seed-best}}\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    assert main(["eval", "run", "--config", str(cfg), "--out", str(out)]) == 0
    assert _baseline(_card(out), "always-cheap")["models"] == {"seed-cheap": 24}


def test_eval_requires_action() -> None:
    with pytest.raises(SystemExit):
        main(["eval"])


def test_eval_run_tool_search_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "sb_test_search.py").write_text(
        "def search(query, tools):\n    return [t['name'] for t in tools]\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out"
    args = ["eval", "run", "--tool-search", "sb_test_search:search", "--out", str(out)]
    assert main(args) == 0
    assert isinstance(_card(out)["search_recall_at_5"], float)


def test_eval_run_bad_tool_search_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "run", "--tool-search", "no_such_mod:search"]) == 2
    assert "no_such_mod" in capsys.readouterr().err


def test_eval_run_unicode_dataset(tmp_path: Path) -> None:
    data = tmp_path / "u.jsonl"
    data.write_text(_dataset_line("Zoë Müller 张伟") + "\n", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["eval", "run", "--dataset", str(data), "--out", str(out)]) == 0
    assert (out / "scorecard.json").read_bytes().decode("utf-8")


def test_eval_run_model_missing_from_responses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "sb.yaml"
    cfg.write_text("router: {tiers: {simple: seed-cheap, reasoning: ghost}}\n", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["eval", "run", "--config", str(cfg), "--out", str(out)]) == 0
    assert "'ghost' has no recorded responses" in capsys.readouterr().err
    best = _baseline(_card(out), "always-best")
    assert best["unscorable"] == best["records"]


def test_eval_run_out_is_a_file_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "afile"
    target.write_text("x", encoding="utf-8")
    assert main(["eval", "run", "--out", str(target)]) == 2
    err = capsys.readouterr().err
    assert "cannot write scorecard" in err
    assert "Traceback" not in err


def test_eval_run_unknown_client_model_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["eval", "run", "--client-model", "ghost", "--out", str(out)]) == 0
    assert "'ghost' has no recorded responses" in capsys.readouterr().err


def test_eval_run_no_covering_record_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def line(record_id: str, model: str) -> str:
        record = json.loads(_dataset_line("Ana", record_id))
        record["responses"] = {model: record["responses"]["seed-cheap"]}
        return json.dumps(record)

    data = tmp_path / "data.jsonl"
    data.write_text(line("u1", "m1") + "\n" + line("u2", "m2") + "\n", encoding="utf-8")
    assert main(["eval", "run", "--dataset", str(data), "--out", str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "set router.tiers to fix the ladder" in err
    assert "Traceback" not in err


def test_eval_run_without_tiers_uses_the_ladder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["eval", "run", "--out", str(out)]) == 0
    assert (
        "no router.tiers; using the model ladder: simple=seed-cheap, medium=seed-mid, "
        "complex=seed-mid, reasoning=seed-best"
    ) in capsys.readouterr().err
    assert set(_card(out)["candidate"]["models"]) <= {"seed-cheap", "seed-mid", "seed-best"}


def test_eval_run_with_tiers_does_not_derive_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "sb.yaml"
    cfg.write_text("router: {tiers: {simple: seed-cheap, reasoning: seed-cheap}}\n")
    out = tmp_path / "out"
    assert main(["eval", "run", "--config", str(cfg), "--out", str(out)]) == 0
    assert "no router.tiers" not in capsys.readouterr().err
    assert _card(out)["candidate"]["models"] == {"seed-cheap": 24}


def test_eval_run_measures_recall_by_default(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert main(["eval", "run", "--out", str(out)]) == 0
    assert isinstance(_card(out)["search_recall_at_5"], float)
