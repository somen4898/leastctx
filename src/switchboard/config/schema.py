"""Validated schema for ``switchboard.yaml``."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from switchboard.core.types import Tier, Trust


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolConfig(_Strict):
    trust: Trust = "third_party"


class RouterConfig(_Strict):
    tiers: dict[Tier, str] = Field(default_factory=dict)
    """Model assigned to each complexity tier."""


class MinimizerConfig(_Strict):
    policy: Path | None = None
    """Policy table file. Relative paths resolve against the directory of ``switchboard.yaml``.
    ``None`` means the packaged default policy."""

    @field_validator("policy")
    @classmethod
    def _resolve_relative(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        base = (info.context or {}).get("base_dir")
        if value is not None and base is not None and not value.is_absolute():
            return Path(base) / value
        return value


class PluginsConfig(_Strict):
    """Each value is an entry-point name in the matching group, or a dotted path
    (``pkg.module:Attr`` or ``pkg.module.Attr``)."""

    router: str = "passthrough"
    tool_selector: str = "passthrough"
    minimizer: str = "identity"


class SwitchboardConfig(_Strict):
    tools: dict[str, ToolConfig] = Field(default_factory=dict)
    """Keyed by ``"server/tool"`` or bare ``"tool"``."""
    router: RouterConfig = Field(default_factory=RouterConfig)
    minimizer: MinimizerConfig = Field(default_factory=MinimizerConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)

    def trust_for(self, tool: str, server: str | None = None) -> Trust:
        """Trust for a tool: ``"server/tool"`` entry, then ``"tool"``, then third-party."""
        keys = ([f"{server}/{tool}"] if server else []) + [tool]
        for key in keys:
            if key in self.tools:
                return self.tools[key].trust
        return "third_party"
