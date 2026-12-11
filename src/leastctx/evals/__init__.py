"""Eval harness: replay recorded responses through pipelines and score them."""

from leastctx.evals.baselines import (
    FixedRouter,
    SeededRandomRouter,
    build_baselines,
    model_ladder,
)
from leastctx.evals.pipeline import (
    Pipeline,
    RecordResult,
    bm25_tool_search,
    run_record,
    run_suite,
)
from leastctx.evals.records import (
    Cost,
    DatasetError,
    EvalRecord,
    RecordedResponse,
    SensitiveSpan,
    load_dataset,
    load_seed_dataset,
    parse_dataset,
)
from leastctx.evals.scorecard import (
    PipelineSummary,
    Scorecard,
    TargetStatus,
    build_scorecard,
    summarize,
    to_json,
    to_markdown,
)
from leastctx.evals.scorers import ToolSearch

__all__ = [
    "Cost",
    "DatasetError",
    "EvalRecord",
    "FixedRouter",
    "Pipeline",
    "PipelineSummary",
    "RecordResult",
    "RecordedResponse",
    "Scorecard",
    "SeededRandomRouter",
    "SensitiveSpan",
    "TargetStatus",
    "ToolSearch",
    "bm25_tool_search",
    "build_baselines",
    "build_scorecard",
    "load_dataset",
    "load_seed_dataset",
    "model_ladder",
    "parse_dataset",
    "run_record",
    "run_suite",
    "summarize",
    "to_json",
    "to_markdown",
]
