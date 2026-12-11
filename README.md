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
  cli/         `switchboard` entry point; stubs. C fills `wrap`/`unwrap`/`proxy`,
               D fills `gateway`, A fills `eval`
tests/
```

Shared files (`pyproject.toml`, `.github/workflows/switchboard.yml`) are owned by worker A; others ask
A for changes. Changing anything in `core/types.py` or `core/interfaces.py` needs agreement from all
workers.

## Checks

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

## Plug-ins

`switchboard.yaml`:

```yaml
tools:
  send_email: {trust: internal}   # internal | partner | third_party (default for unlisted tools)
router:
  tiers: {simple: <model>, medium: <model>, complex: <model>, reasoning: <model>}
plugins:                          # entry-point name or dotted path (pkg.mod:Attr)
  router: passthrough
  tool_selector: passthrough
  minimizer: identity
```

Entry-point groups: `switchboard.routers`, `switchboard.tool_selectors`, `switchboard.minimizers`.
A plug-in is a zero-argument callable (usually a class) returning an object that implements the
interface.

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

## Extras

`gateway` (litellm), `mcp` (fastmcp), `presidio`, `testing` (pytest, jsonschema). The core installs
only pydantic and pyyaml.

## PyPI name

`switchboard` is taken on PyPI (an unrelated feature-flag library, v1.7.0). The import name can
stay `switchboard`, but publishing needs a different distribution name.
