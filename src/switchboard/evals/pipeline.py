"""A router, tool selector and minimizer wired together under a name."""

from __future__ import annotations

from dataclasses import dataclass

from switchboard.core.interfaces import Minimizer, Router, ToolSelector


@dataclass(frozen=True)
class Pipeline:
    name: str
    router: Router
    selector: ToolSelector
    minimizer: Minimizer
