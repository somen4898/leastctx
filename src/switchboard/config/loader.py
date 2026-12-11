"""Load ``switchboard.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml

from switchboard.config.schema import SwitchboardConfig


def load_config(path: Path) -> SwitchboardConfig:
    """Parse and validate a config file. An empty file yields all defaults.

    Raises ``pydantic.ValidationError`` on schema errors and ``yaml.YAMLError`` on bad YAML.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SwitchboardConfig.model_validate(data, context={"base_dir": path.parent})
