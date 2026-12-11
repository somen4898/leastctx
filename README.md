# Switchboard

Routing bundle for AI agents: picks the model, limits the tools the model sees, strips tool calls
down to what each tool needs, and measures all of it. Design: `../docs/superpowers/specs/2026-12-11-routing-bundle-design.md`.

Status: step 0 skeleton. Interfaces and data shapes are frozen; every feature folder is empty.

## Layout

```
src/switchboard/
  core/        frozen interfaces (Router, ToolSelector, Minimizer), data shapes, session store,
               value hashing, trace sink, no-op defaults, contract-test suites (core/contracts)
  config/      switchboard.yaml schema + loader, plug-in registry
  evals/       worker A
  minimizer/   worker B
  mcp_proxy/   worker C
  gateway/     worker D
  router/      worker D
  tools/       worker D
  adapters/    worker C (LangGraph adapter, later)
  cli/         `switchboard` entry point. One module per subcommand, each with
               `register(subparsers)`: eval_cmd.py (A), proxy_cmd.py and wrap_cmd.py (C),
               gateway_cmd.py (D). All are stubs that exit 2.
tests/         see "Tests" below
```

Shared files (`pyproject.toml`, `.github/workflows/switchboard.yml`) are owned by worker A; others ask
A for changes. Changing anything in `core/types.py` or `core/interfaces.py` needs agreement from all
workers.

## Checks

```sh
uv sync            # dev group includes the gateway, mcp and evals extras
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q   # includes a uv build check that package data ships in the wheel
```

`LITELLM_LOCAL_MODEL_COST_MAP=True` is set in CI and by `tests/conftest.py`, so litellm never
fetches its price map.

## Tests

- One folder per area: `tests/<area>/` with areas `core`, `config` (step 0) and `evals` (A),
  `minimizer` (B), `mcp_proxy` (C), `gateway`, `router`, `tools` (D), `cli` (one stub test file
  per command; each worker deletes only its own).
- No `__init__.py` anywhere in `tests/`; test file basenames are unique across all of `tests/`
  (prefix with the area if in doubt, e.g. `test_minimizer_policy.py`).
- Shared fixtures go only in `tests/conftest.py`; no other `conftest.py`.
- `tests/core/test_tests_layout.py` enforces all three.
- Non-`.py` package data (policy `*.yaml`, seed `*.jsonl`) goes under `src/switchboard/`;
  `tests/core/test_wheel_contents.py` checks it ships in the wheel.

## Plug-ins

`switchboard.yaml`:

```yaml
tools:                            # key: "server/tool" or bare "tool"; lookup tries that order
  send_email: {trust: internal}   # internal | partner | third_party (default for unlisted tools)
  github/create_issue: {trust: partner}
minimizer:
  policy: policies/strict.yaml    # optional; relative to this file; omit for the packaged default
router:
  tiers: {simple: <model>, medium: <model>, complex: <model>, reasoning: <model>}
plugins:                          # entry-point name or dotted path (pkg.mod:Attr)
  router: passthrough
  tool_selector: passthrough
  minimizer: identity
```

Entry-point groups and registered names:

| Group | No-op default (current) | Real implementation (registered, built by) |
|---|---|---|
| `switchboard.routers` | `passthrough` | `tiered` → `switchboard.router.tiered:TieredRouter` (D) |
| `switchboard.tool_selectors` | `passthrough` | `provider` → `switchboard.tools.selector:ProviderToolSelector` (D) |
| `switchboard.minimizers` | `identity` | `policy` → `switchboard.minimizer:PolicyMinimizer` (B) |

The `PluginsConfig` defaults stay on the no-op plug-ins until the real ones exist; they flip to
`tiered` / `provider` / `policy` at integration.

A plug-in is a factory (usually a class). If its signature has a `config` parameter it receives
the loaded `SwitchboardConfig` as `config=`; otherwise it is called with no arguments.

Core also exports `MinimizerBlocked(field_path, reason)` (a minimizer may raise it to refuse a
call; the message must never contain the raw value) and `SENSITIVE_DATA_TYPES`, the shared
vocabulary for `Change.data_type` and policy rows.

Every implementation must pass its contract suite. Install the `testing` extra, then:

```python
import pytest
from switchboard.core.contracts import MinimizerContract


class TestMyMinimizer(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return MyMinimizer()
```

`RouterContract` also lets you override `allowed_models` and `requests`, and set
`allows_network = True` for opt-in routers that call out. MCP proxy and gateway contract tests are
integration tests owned by workers C and D.

## Gateway

```
LITELLM_MASTER_KEY=<key> uv run switchboard gateway --config switchboard.yaml
```

Clients send the master key as their API key. It listens on 127.0.0.1:4000 by default.
`--write-config PATH` only writes the LiteLLM YAML and exits.

- Tier models need a provider prefix (`anthropic/claude-sonnet-4-5`). Select the plug-ins with
  `plugins: {router: tiered, tool_selector: provider}`.
- Sessions are per caller (API key or user). Set the `x-switchboard-session` header to name a
  conversation. Sessions are isolated per API key (or LiteLLM `user_id`). With only the master key,
  every client shares one caller scope; give each user or agent its own LiteLLM virtual key to keep
  their sessions apart.
- Tool lists of 20 or fewer pass through untouched. Larger ones use native tool search on Claude
  Sonnet, Haiku and Opus 4.5+ and OpenAI gpt-5.4+ (Responses API, via the `openai/responses/`
  prefix, added automatically). Other providers pass through.
- Trace events go to `--trace` (default `switchboard-trace.jsonl`).
- The `FallbackToolSelector` (BM25 `search_tools`/`call_tool`) is experimental: recall@5 is 0.43
  against the 0.95 target, and the comparison with LiteLLM's `deferred_tools` emulate mode has not
  been run. The gateway does not execute `search_tools`/`call_tool`.
- Running `litellm --config <generated file>` directly, without `switchboard gateway`, makes litellm
  fetch its price map from the internet at import; `switchboard gateway` sets
  `LITELLM_LOCAL_MODEL_COST_MAP=True` to prevent that.

## Extras

`gateway` (`litellm[proxy]==1.113.2`), `mcp` (`fastmcp>=4.2,<5`), `evals` (jsonschema), `presidio`,
`testing` (pytest, jsonschema). The core installs only pydantic and pyyaml. All extras lock
together (litellm 1.113.2, fastmcp 4.2.8, mcp 2.3.0, fastapi 0.167.0, starlette 1.10.0).

## PyPI name

`switchboard` is taken on PyPI (an unrelated feature-flag library, v1.7.0). The import name can
stay `switchboard`, but publishing needs a different distribution name.
