from pathlib import Path

import pytest
from pydantic import ValidationError

from switchboard.config import (
    PluginError,
    load_config,
    load_minimizer,
    load_router,
    load_tool_selector,
)
from switchboard.core import IdentityMinimizer, PassthroughRouter, PassthroughToolSelector


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "switchboard.yaml"
    path.write_text(text)
    return path


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, ""))
    assert cfg.tools == {}
    assert cfg.plugins.router == "passthrough"


def test_full_config(tmp_path: Path) -> None:
    cfg = load_config(
        _write(
            tmp_path,
            """
tools:
  send_email: {trust: internal}
  crm: {trust: partner}
  web_search: {}
router:
  tiers: {simple: cheap-model, reasoning: big-model}
plugins:
  minimizer: switchboard.core.defaults:IdentityMinimizer
""",
        )
    )
    assert cfg.trust_for("send_email") == "internal"
    assert cfg.trust_for("crm") == "partner"
    assert cfg.trust_for("web_search") == "third_party"
    assert cfg.trust_for("unlisted") == "third_party"
    assert cfg.router.tiers == {"simple": "cheap-model", "reasoning": "big-model"}
    assert isinstance(load_minimizer(cfg.plugins.minimizer), IdentityMinimizer)


@pytest.mark.parametrize(
    "text",
    [
        "tools: {x: {trust: friendly}}",
        "router: {tiers: {huge: m}}",
        "unknown_key: 1",
        "plugins: {router: 3, extra: y}",
    ],
)
def test_invalid_config_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, text))


def test_default_plugins_resolve_via_entry_points() -> None:
    assert isinstance(load_router("passthrough"), PassthroughRouter)
    assert isinstance(load_tool_selector("passthrough"), PassthroughToolSelector)
    assert isinstance(load_minimizer("identity"), IdentityMinimizer)


@pytest.mark.parametrize(
    "ref",
    ["switchboard.core.defaults:PassthroughRouter", "switchboard.core.defaults.PassthroughRouter"],
)
def test_dotted_paths_resolve(ref: str) -> None:
    assert isinstance(load_router(ref), PassthroughRouter)


@pytest.mark.parametrize(
    "ref",
    [
        "nope",
        "switchboard.core.defaults:Missing",
        "no_such_module:X",
        "switchboard.core.defaults:IdentityMinimizer",
    ],
)
def test_bad_references_raise(ref: str) -> None:
    with pytest.raises(PluginError):
        load_router(ref)
