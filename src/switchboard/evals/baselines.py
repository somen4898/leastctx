"""Rule-4 baselines: fixed and seeded-random routers, the model ladder, baseline pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256

from switchboard.config.schema import SwitchboardConfig
from switchboard.core import (
    ChatRequest,
    IdentityMinimizer,
    ModelChoice,
    PassthroughRouter,
    PassthroughToolSelector,
    Router,
    Session,
)
from switchboard.evals.pipeline import Pipeline
from switchboard.evals.records import EvalRecord

_TIER_ORDER = ("simple", "medium", "complex", "reasoning")


def _pinned(request: ChatRequest, session: Session) -> ModelChoice | None:
    if session.pin is not None and not request.is_new_user_turn:
        return session.pin
    return None


class FixedRouter:
    """Always routes to one model."""

    def __init__(self, model: str) -> None:
        self._model = model

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        return _pinned(request, session) or ModelChoice(
            self._model, None, f"fixed:{self._model}", False
        )


class SeededRandomRouter:
    """Content-blind pick from ``models``, deterministic per (seed, session id)."""

    def __init__(self, models: Sequence[str], seed: int = 0) -> None:
        if not models:
            raise ValueError("models must not be empty")
        self._models = tuple(models)
        self._seed = seed

    def pick(self, request: ChatRequest, session: Session) -> ModelChoice:
        pinned = _pinned(request, session)
        if pinned is not None:
            return pinned
        digest = sha256(f"{self._seed}:{request.session_id}".encode()).digest()
        index = int.from_bytes(digest[:8], "big") % len(self._models)
        return ModelChoice(self._models[index], None, "random-tier", False)


def model_ladder(config: SwitchboardConfig, records: Sequence[EvalRecord]) -> list[str]:
    """Models cheap to best: tiers in order, else by mean cost on fully recorded records."""
    tiers = config.router.tiers
    if tiers:
        return list(dict.fromkeys(tiers[t] for t in _TIER_ORDER if t in tiers))
    seen = {m for record in records for m in record.responses}
    covering = [r for r in records if seen <= r.responses.keys()]
    if not covering:
        raise ValueError(
            "no record has responses for every model; set router.tiers to fix the ladder"
        )
    mean = {m: sum(r.responses[m].cost.total_cost for r in covering) / len(covering) for m in seen}
    return sorted(seen, key=lambda m: (mean[m], m))


def build_baselines(ladder: Sequence[str], seed: int = 0) -> list[Pipeline]:
    if not ladder:
        raise ValueError("ladder must not be empty")
    selector = PassthroughToolSelector()
    minimizer = IdentityMinimizer()
    routers: list[tuple[str, Router]] = [
        ("no-bundle", PassthroughRouter()),
        ("always-cheap", FixedRouter(ladder[0])),
        ("always-best", FixedRouter(ladder[-1])),
        ("random-tier", SeededRandomRouter(ladder, seed)),
    ]
    return [Pipeline(name, router, selector, minimizer) for name, router in routers]
