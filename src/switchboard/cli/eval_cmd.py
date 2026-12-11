"""``switchboard eval run``: replay the eval dataset and write the scorecard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from switchboard.config.schema import RouterConfig, SwitchboardConfig
from switchboard.router.tiered import TIER_ORDER


def register(sub: argparse._SubParsersAction[Any]) -> None:
    eval_parser = sub.add_parser("eval", help="run the eval suite and print the scorecard")
    actions = eval_parser.add_subparsers(dest="eval_command", required=True)
    run_parser = actions.add_parser("run", help="replay a dataset through the pipelines")
    run_parser.add_argument("--dataset", type=Path, help="JSONL dataset (default: packaged seed)")
    run_parser.add_argument(
        "--config", type=Path, help="switchboard.yaml (default: ./switchboard.yaml if present)"
    )
    run_parser.add_argument("--out", type=Path, default=Path("switchboard-eval"))
    run_parser.add_argument(
        "--client-model", help="model the client asked for (default: ladder[-1])"
    )
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument(
        "--tool-search", help="dotted path 'pkg.mod:func' to a ToolSearch (default: BM25)"
    )
    run_parser.set_defaults(func=run)


def _fail(message: str) -> int:
    print(f"switchboard eval: {message}", file=sys.stderr)
    return 2


def _with_ladder_tiers(config: SwitchboardConfig, ladder: list[str]) -> SwitchboardConfig:
    """Spread the cheap-to-best ladder over the tiers (config without ``router.tiers``)."""
    last = len(ladder) - 1
    tiers = {tier: ladder[round(i * last / 3)] for i, tier in enumerate(TIER_ORDER)}
    print(
        "switchboard eval: no router.tiers; using the model ladder: "
        + ", ".join(f"{tier}={model}" for tier, model in tiers.items()),
        file=sys.stderr,
    )
    return config.model_copy(update={"router": RouterConfig(tiers=tiers)})


def run(args: argparse.Namespace) -> int:
    import pydantic
    import yaml

    from switchboard.config import (
        PluginError,
        load_config,
        load_minimizer,
        load_router,
        load_tool_selector,
        resolve,
    )

    try:
        from switchboard.evals import (
            DatasetError,
            Pipeline,
            bm25_tool_search,
            build_baselines,
            build_scorecard,
            load_dataset,
            load_seed_dataset,
            model_ladder,
            run_suite,
            to_json,
            to_markdown,
        )
    except ModuleNotFoundError as e:
        if e.name == "jsonschema":
            return _fail("switchboard eval needs jsonschema: pip install 'switchboard[evals]'")
        raise

    try:
        records = load_dataset(args.dataset) if args.dataset else load_seed_dataset()
        config_path: Path | None = args.config
        if config_path is None and Path("switchboard.yaml").is_file():
            config_path = Path("switchboard.yaml")
        config = load_config(config_path) if config_path else SwitchboardConfig()
        ladder = model_ladder(config, records)
        if not config.router.tiers:
            config = _with_ladder_tiers(config, ladder)
        candidate = Pipeline(
            "candidate",
            load_router(config.plugins.router, config),
            load_tool_selector(config.plugins.tool_selector, config),
            load_minimizer(config.plugins.minimizer, config),
        )
        search = resolve(args.tool_search, group="") if args.tool_search else bm25_tool_search
    except (DatasetError, yaml.YAMLError, PluginError, FileNotFoundError) as e:
        return _fail(str(e))
    except pydantic.ValidationError as e:
        return _fail(str(e))
    except ValueError as e:
        return _fail(str(e))
    recorded = {m for r in records for m in r.responses}
    client_model: str = args.client_model or ladder[-1]
    for model in dict.fromkeys([*ladder, client_model]):
        if model not in recorded:
            print(
                f"switchboard eval: warning: model '{model}' has no recorded responses; "
                "its records are unscorable",
                file=sys.stderr,
            )
    results = run_suite(
        candidate,
        build_baselines(ladder, seed=args.seed),
        records,
        client_model=client_model,
        trust_for=config.trust_for,
        search=search,
    )
    card = build_scorecard(results)
    markdown = to_markdown(card)

    out: Path = args.out
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "scorecard.md").write_text(markdown, encoding="utf-8")
        (out / "scorecard.json").write_text(to_json(card), encoding="utf-8")
    except OSError as e:
        return _fail(f"cannot write scorecard to {out}: {e}")
    print(markdown)
    for name in ("scorecard.md", "scorecard.json"):
        print(f"switchboard eval: wrote {(out / name).resolve()}", file=sys.stderr)
    return 0
