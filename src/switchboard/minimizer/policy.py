"""Policy table: rows of (trust, data_type, field_purpose) -> action. First match wins."""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from switchboard.core import Action, SensitiveDataType, Trust
from switchboard.minimizer.fields import FieldPurpose

_CONFIG = ConfigDict(extra="forbid", frozen=True)
_PACKAGED_LABEL = "<packaged default_policy.yaml>"


class PolicyError(ValueError):
    """The policy file is missing, unreadable, not valid YAML, or fails validation."""


class Rule(BaseModel):
    model_config = _CONFIG

    trust: Trust | Literal["*"]
    data_type: SensitiveDataType | Literal["*"]
    field_purpose: FieldPurpose | Literal["*"]
    action: Action


@dataclass(frozen=True)
class Decision:
    action: Action
    unsure: bool


def _default_unsure() -> dict[Trust, Action]:
    return {"internal": "keep", "partner": "remove", "third_party": "remove"}


class Policy(BaseModel):
    model_config = _CONFIG

    unsure: dict[Trust, Action] = Field(default_factory=_default_unsure)
    rules: tuple[Rule, ...] = ()

    def decide(self, trust: Trust, data_type: str, purpose: FieldPurpose) -> Decision:
        for rule in self.rules:
            if (
                (rule.trust == "*" or rule.trust == trust)
                and (rule.data_type == "*" or rule.data_type == data_type)
                and (rule.field_purpose == "*" or rule.field_purpose == purpose)
            ):
                return Decision(rule.action, False)
        return Decision(self.unsure.get(trust, "remove"), True)


def load_policy(path: Path | None = None) -> Policy:
    if path is None:
        label = _PACKAGED_LABEL
        read = resources.files("switchboard.minimizer").joinpath("default_policy.yaml").read_text
    else:
        label = str(path)
        read = path.read_text
    try:
        data: Any = yaml.safe_load(read(encoding="utf-8"))
        return Policy.model_validate({} if data is None else data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise PolicyError(f"invalid policy {label}: {exc}") from exc
