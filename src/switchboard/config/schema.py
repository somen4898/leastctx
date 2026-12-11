"""Validated schema for ``switchboard.yaml``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from switchboard.core.types import Tier, Trust


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolConfig(_Strict):
    trust: Trust = "third_party"


class RouterConfig(_Strict):
    tiers: dict[Tier, str] = Field(default_factory=dict)
    """Model assigned to each complexity tier."""


class PluginsConfig(_Strict):
    """Each value is an entry-point name in the matching group, or a dotted path
    (``pkg.module:Attr`` or ``pkg.module.Attr``)."""

    router: str = "passthrough"
    tool_selector: str = "passthrough"
    minimizer: str = "identity"


class SwitchboardConfig(_Strict):
    tools: dict[str, ToolConfig] = Field(default_factory=dict)
    router: RouterConfig = Field(default_factory=RouterConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)

    def trust_for(self, tool_name: str) -> Trust:
        """Trust level for a tool; unlisted tools count as third-party."""
        tool = self.tools.get(tool_name)
        return tool.trust if tool else "third_party"
