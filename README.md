# withheld

**Model routing, cache-safe tool selection, per-tool argument minimization and one eval scorecard for AI agents. Free by default, every part pluggable.**

withheld is an open-source Python bundle that sits between an AI agent and the models and tools it uses. It picks a model per conversation (by configuring [LiteLLM](https://github.com/BerriAI/litellm) rather than shipping another router), shows the model only the tools it needs without breaking the provider's prompt cache (by switching on the providers' own tool search rather than filtering the tool list), and strips every tool call down to the data that tool needs (by reading the tool's own JSON Schema, not only by scanning for PII patterns). One eval run then scores routing quality, cost and privacy leakage side by side, against fixed baselines, so any savings claim comes with a comparison.

### What it does

- **Model routing via LiteLLM.** LiteLLM's offline heuristic complexity classifier sorts a conversation into a tier (simple, medium, complex, reasoning) and you assign a model to each tier. withheld adds one rule: the model is pinned for the conversation and may change only at a new user message.
- **Cache-safe tool selection.** Large tool sets go to the provider's native tool search (Anthropic, OpenAI): every tool is sent with `defer_loading: true` and the model searches for what it needs. The tool list is planned once per session and is byte-identical on every turn. Small tool sets and other providers pass through untouched.
- **Schema-aware argument minimization.** An MCP proxy checks each tool call against that tool's input schema: undeclared arguments are dropped, each field's purpose is inferred, free text is scanned for sensitive values, and a policy table (tool trust x data type x field purpose) decides keep, generalize, truncate or remove. Every change is audited with a salted hash, never the value.
- **One scorecard for routing quality, cost and leakage.** A replay-based eval harness runs your configured pipeline and four baselines over a dataset at no API cost and reports routing accuracy, tool exposure, dollars (including cache reads), call validity, leaks before and after minimization, and whether the routing choice itself hints at how sensitive a request was.

> [!IMPORTANT]
> **Status: early, pre-release (0.0.0). Not published to PyPI.**
>
> - **Tested with unit and contract tests, no network.** All tests run offline; provider calls are faked or replayed.
> - **The gateway has been verified only against a local stand-in provider**, not yet against live Claude or OpenAI endpoints.
> - **The eval seed set is small and synthetic.** The 24 seed records and their model responses are hand-written; no response in the seed set was recorded from a real model. Seed-set numbers show that the harness works, not how well routing works on real traffic. On the current seed set two of the three targets fail (see [the scorecard](#sample-output-synthetic-seed-set)).
> - **The opt-in BM25 fallback tool search is experimental**: recall@5 is 0.43 on its test fixture, against a design target of 0.95. It is off by default, and the gateway does not execute its `search_tools` / `call_tool` pair.
> - Interfaces may still change.

## Contents

- [Architecture](#architecture)
  - [The whole system](#the-whole-system)
  - [One request and one tool call](#one-request-and-one-tool-call)
  - [Model pinning and switching](#model-pinning-and-switching)
  - [The minimizer's decision flow](#the-minimizers-decision-flow)
- [How tool selection works here, and how others do it](#how-tool-selection-works-here-and-how-others-do-it)
- [How minimization differs from PII redaction](#how-minimization-differs-from-pii-redaction)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [The eval scorecard](#the-eval-scorecard)
- [Design rules](#design-rules)
- [Plug-ins and contract tests](#plug-ins-and-contract-tests)
- [Not in v1](#not-in-v1)
- [Roadmap](#roadmap)
- [Project layout](#project-layout)
- [Development](#development)
- [Security notes on LiteLLM](#security-notes-on-litellm)
- [Licence](#licence)
- [Acknowledgements](#acknowledgements)

## Architecture

An agent changes two settings to use withheld:

1. **Its model URL points at the gateway.** The gateway is LiteLLM's proxy with a withheld pre-call hook. Model choice and tool-search setup happen here.
2. **Its MCP config points at the proxy.** `withheld wrap mcp.json` rewrites an existing config so each local tool server runs behind a minimizing proxy (`withheld unwrap` restores it). Tool-call arguments are minimized here, before they reach the real tool.

The two halves are independent: you can run only the proxy, only the gateway, or both. The eval harness uses the same plug-ins as the live path.

### The whole system

```mermaid
flowchart LR
    agent["Agent"]

    subgraph gw["Gateway: LiteLLM proxy + hook"]
        router["Router: tier, pin"]
        selector["Tool selector: plan once per session"]
        cost["Cost capture"]
    end

    subgraph providers["Model providers"]
        anthropic["Anthropic: native tool search"]
        openai["OpenAI: native tool search"]
        other["Others: tools pass through"]
    end

    subgraph proxy["MCP proxy, one per tool server"]
        minimizer["Minimizer"]
        audit["Audit trace, JSONL, hashes only"]
    end

    upstream["Upstream MCP tool servers"]

    subgraph evals["Eval harness, offline replay"]
        dataset["Dataset: JSONL records"]
        pipelines["Candidate pipeline + 4 baselines"]
        card["Scorecard: md + json"]
    end

    config["withheld.yaml"]

    agent -- "chat requests" --> gw
    gw --> anthropic
    gw --> openai
    gw --> other
    agent -- "MCP tool calls" --> proxy
    minimizer --> audit
    proxy -- "minimized arguments" --> upstream
    config -.-> gw
    config -.-> proxy
    config -.-> evals
    dataset --> pipelines --> card
```

| Component | Built on | What withheld adds |
|---|---|---|
| Gateway | LiteLLM proxy (pinned to `litellm[proxy]==1.113.2`) | Pre-call hook: session id, router, tool plan, tool-list rendering; generated LiteLLM config; cost events with cache breakdown |
| Router | LiteLLM's heuristic `ComplexityRouter` (offline, no API calls) | Per-session pin, switching rule, tier-to-model mapping |
| Tool selector | Anthropic and OpenAI native tool search | Once-per-session plan, passthrough rules, `defer_loading` rendering, experimental BM25 fallback |
| MCP proxy | [FastMCP](https://github.com/PrefectHQ/fastmcp) `create_proxy` + middleware | Minimizing middleware, `wrap` / `unwrap`, JSONL audit trace |
| Minimizer | Nothing (no external dependency) | Schema walk, field classifier, regex detectors, policy table |
| Eval harness | jsonschema | Replay runner, scorers, baselines, scorecard |

### One request and one tool call

The agent talks to the gateway for model turns and to the proxy for tool calls. The two never talk to each other in v1, which is why the minimizer judges a call from the tool's definition and not from the conversation.

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent
    participant G as Gateway
    participant P as Provider
    participant X as MCP proxy
    participant U as Tool server
    participant T as Audit trace

    A->>G: chat request with 40 tools
    G->>G: derive session id, look up session
    G->>G: router picks tier model and pins it
    G->>G: selector plans tools once (native mode)
    G->>P: tool_search tool + 40 tools with defer_loading
    P-->>G: model searches, then calls web_search
    G-->>A: response with tool call
    A->>X: tools/call web_search with arguments
    X->>X: minimize against the tool schema and trust level
    X->>T: event with field paths, actions, value hashes
    X->>U: minimized arguments
    U-->>X: tool result
    X-->>A: tool result, unchanged
    A->>G: next request with the tool result
    G->>G: tool-result step, so the pin holds
    G->>P: same model, byte-identical tool list
```

Session ids come from, in order: an `x-withheld-session` header, LiteLLM's `litellm_session_id`, `metadata.session_id`, or a salted hash of the system prompt plus the first user message. Sessions are scoped per caller (LiteLLM user id or API key), live in memory, and expire after 60 minutes idle.

### Model pinning and switching

Changing the model mid-way through a chain of tool calls would break both the prompt cache and the tool calls themselves, so the router only reconsiders at a new user message:

```mermaid
stateDiagram-v2
    state Decide <<choice>>
    [*] --> Pinned: first request, classify and pin
    Pinned --> Pinned: tool-call step, keep pin
    Pinned --> Decide: new user message
    Decide --> Pinned: higher tier, switch up
    Decide --> Pinned: two or more tiers lower, switch down
    Decide --> Pinned: same tier or one lower, keep pin
    Pinned --> [*]: 60 minutes idle, session expires
```

A message is a tool-call step, never a new user turn, when it has the `tool` role or is a user message that contains any `tool_result` block (even mixed with text). Switching up happens on any higher tier; switching down needs a gap of at least two tiers, so a conversation does not bounce between neighbouring models. If a tier has no model assigned, the router uses the next tier up, then the next tier down.

### The minimizer's decision flow

```mermaid
flowchart TD
    callArgs["Tool call arguments"] --> declared{"Key declared in the tool's inputSchema?"}
    declared -- "no" --> dropKey["Remove, audit as undeclared"]
    declared -- "yes" --> nested{"Object or array?"}
    nested -- "yes" --> recurse["Walk into it with its sub-schema"]
    recurse --> declared
    nested -- "no" --> classify["Classify the field: name, format, description, type"]
    classify --> purpose{"Field purpose"}
    purpose -- "free_text" --> detect["Run detectors on the text"]
    detect --> lookupSpan["Policy lookup per detected span"]
    purpose -- "recipient, contact, credential, identifier, date, url, other" --> lookupWhole["Policy lookup on the whole value"]
    lookupSpan --> action{"Action"}
    lookupWhole --> action
    action -- "keep" --> keep["Keep, audit if the unsure default applied"]
    action -- "generalize" --> gen["Date of birth to year, email to domain"]
    action -- "truncate" --> trunc["Card, phone, SSN to last 4 digits"]
    action -- "remove" --> rm["Remove the span or the field"]
    gen --> valid{"Still valid for format, minLength, pattern?"}
    trunc --> valid
    rm --> required{"Field required, or array below minItems?"}
    valid -- "no" --> rm
    valid -- "yes" --> done["Forward the minimized call"]
    keep --> done
    required -- "no" --> done
    required -- "yes" --> blocked["Block the call with a tool error"]
```

**The policy table** is a list of rows `{trust, data_type, field_purpose, action}`; `*` matches anything and the first matching row wins. If no row matches, the `unsure` default for that trust level applies (shipped: `internal: keep`, `partner: remove`, `third_party: remove`), and an unsure keep is still written to the audit trace.

**Trust levels** (`internal`, `partner`, `third_party`) are set per tool in `withheld.yaml`, keyed `server/tool` or bare `tool`. Unlisted tools are third-party.

**Blocked rather than invalid.** If removing a value would leave a required field missing, push an array below `minItems`, or break a `format`, `minLength` or `pattern` constraint, the minimizer does not forward a broken call. It raises `MinimizerBlocked`, and the proxy returns `blocked by policy at /field/path` as a tool error that the model can see and react to. The error names the field path, never the value.

**Detectors** are built-in regular expressions with checks: email, phone (requires a phone-like cue such as `+`, separators or a keyword), credit card (Luhn), US SSN, date of birth, IP address, street address, and secrets such as API keys. Detection runs on a normalised view of the text (NFKC, format characters dropped, one round of percent-decoding) and maps spans back to the original string.

**Audit trace.** Each proxied call appends one JSONL event (`mcp_proxy.tool_call`, or `mcp_proxy.blocked`) with the server, tool, trust, minimizer name, outcome, minimization time in milliseconds, and one entry per change: JSON Pointer field path, data type, action, detector and an HMAC-SHA256 of the original value under a per-install random salt. Raw values and the names of undeclared keys are never written. The trace file defaults to `~/.config/withheld/traces/mcp-proxy-<server>.jsonl` and is created with mode `0600`.

## How tool selection works here, and how others do it

### The problem

An agent connected to a few MCP servers can easily carry dozens of tools and tens of thousands of tokens of tool definitions on every turn. Selection accuracy drops as the list grows (research summarised below puts the degradation at roughly 30 to 50 tools), and the definitions take context-window space.

The obvious fix, picking a subset of tools per request, collides with prompt caching. On Anthropic, the tool definitions sit at the start of the cached prefix, and [changing them invalidates the whole cache](https://docs.claude.com/en/docs/build-with-claude/prompt-caching): tools, system prompt and messages. A selector that rewrites the `tools` array per request pays a fresh cache write for the whole prefix on every turn.

### Worked cost example

From the [landscape research](docs/research.md) (December 2026): a frontier model at $4 per million input tokens, carrying 55K tokens of tool definitions. Cache reads are billed at 0.05x and cache writes at 1.25x.

| Strategy | Tool-definition cost per turn |
|---|---|
| Send all tools, uncached | $0.220 |
| Send all tools, cached | $0.011 |
| Filter per request down to 8K tokens; the cache breaks every turn (1.25x write) | $0.040, plus the selector call |
| Native tool search (`defer_loading`) | about $0.002 to $0.004, plus the definitions discovered |

So once caching works, per-request filtering costs more than sending everything. Dynamic tool selection is mainly an accuracy and context-window win, and it is only a cost win when the tool list stays fixed.

### Approaches compared

| Approach | Examples | How it picks tools | Effect on the prompt cache | Extra cost per request |
|---|---|---|---|---|
| Send every tool | Default agent behaviour | No selection | Cache-friendly | None, but large prompts and lower accuracy at high tool counts |
| Per-request filtering with an extra LLM call | LangChain `LLMToolSelectorMiddleware` | A model call chooses a subset before the main call | Tool list changes per request, so the cached prefix is rewritten | One extra model call |
| Gateways returning a filtered `tools/list` | Various MCP gateways | Filtered list per request or per client | Breaks the cache when the list changes within a conversation | Depends on gateway |
| Gateway allow and deny lists, per-key tool permissions | Docker MCP Gateway (per-server enablement); per-key tool permissions in API gateways | Static choice of which servers or tools a client may use | Cache-safe when static | None; a governance tool rather than a selector |
| Gateway semantic tool search | AWS AgentCore Gateway (about $0.025 per 1K searches, $0.02 per 100 tools indexed per month), Composio (search free), Cloudflare MCP portals (reported 52 tools from 9.4K to 600 tokens) | Search over indexed tool descriptions | Depends on how results reach the model | Per-search fee on some services |
| Provider-native tool search | [Anthropic tool search](https://docs.claude.com/en/docs/agents-and-tools/tool-use/tool-search-tool) (regex or BM25, or a custom search that returns `tool_reference` blocks, up to 10K tools), [OpenAI `tool_search`](https://platform.openai.com/docs/guides/tools-tool-search) (gpt-5.4 and newer, hosted or client-side) | All tools sent with `defer_loading: true`; the model calls a search tool; discovered definitions are appended inline | Cache preserved: the prefix does not change | No separate meter listed |
| Retrieval research | [RAG-MCP](https://arxiv.org/abs/2505.03275), [MCP-Zero](https://arxiv.org/abs/2506.01056) | RAG-MCP retrieves relevant tool descriptions before the call; MCP-Zero has the model ask for the tools it needs and retrieves them server-first, then tool | Not the papers' focus; whether the cache survives depends on how retrieved tools are inserted | Retrieval cost (embeddings or similar) |
| **withheld** | This project | Plans once per session and delegates search to the provider | Tool list byte-identical on every turn of a session | None in the default setup |

Anthropic reports that its tool search cut one setup from about 77K to 8.7K tokens of tool definitions and raised Opus 4.5 on an MCP evaluation from 79.5% to 88.1%. We have not reproduced these figures.

### What withheld does

withheld does not build its own tool selector. It decides once per session how the tool list is delivered and then leaves selection to the provider.

| Situation | Plan mode | What the model sees |
|---|---|---|
| 20 or fewer tools, any provider | `passthrough` | The client's tool list, forwarded unchanged |
| More than 20 tools, Claude 4.5 or newer (Haiku, Sonnet, Opus) | `native` | `tool_search_tool_bm25` plus every tool with `defer_loading: true` |
| More than 20 tools, OpenAI gpt-5.4 or newer | `native` | `{"type": "tool_search"}` plus every tool with `defer_loading: true` (requests go through LiteLLM's Responses API route, `openai/responses/`, added automatically) |
| More than 20 tools, any other provider | `passthrough` | The client's tool list, unchanged: cache-safe, not trimmed |
| Opt-in: `FallbackToolSelector` | `fallback` | A fixed `search_tools` + `call_tool` pair backed by a local BM25 index. **Experimental**, see the status box |

Details that matter for the cache:

- **Planned once.** `ToolSelector.plan()` runs on the first request of a session (per provider family) and the plan is stored with the session. Rendering is a pure function of the plan and the stored definitions, so the same session gets the same bytes every turn. A contract test checks that the visible tool list is identical on every turn.
- **Tools added mid-session.** In native mode, new function tools are appended as deferred tools. Anything else stays hidden until a new session, with a one-time warning and a trace event, rather than changing the list.
- **LiteLLM settings.** The generated LiteLLM config sets `model_info.deferred_tools` per deployment (`passthrough` for Claude, `native` for OpenAI, `drop` for others) and `drop_params: false`, so the `defer_loading` flag reaches the provider instead of being stripped. `cache_control` is removed from deferred tools, which the provider does not allow on them.
- **Why the threshold.** At 20 tools or fewer the definitions are small, the cache already makes them cheap, and search adds a round trip for no gain.
- **Out of scope for v1.** Gemini's tool search (preview, not reachable through LiteLLM), an AI-based tool picker, and returning Anthropic `tool_reference` blocks from the fallback search.

## How minimization differs from PII redaction

| | Pattern-based PII redaction | Hand-written per-tool rules | Schema-aware minimization (withheld) |
|---|---|---|---|
| Examples | Presidio, LangChain `PIIMiddleware`, DLP services | Per-tool field rules in some commercial MCP data layers | withheld; the research prototype ToolMinimize (no code released) |
| Question it answers | "Does this text contain PII?" | "Which fields of this tool may carry what?" | "What does this tool need, given its own definition?" |
| Undeclared arguments | Passed through if they contain no detected pattern | Depends on the rules written | Always dropped |
| Same email, different tools | Same treatment everywhere | Correct if someone wrote a rule for each tool | Kept in a `to` field of an internal send-email tool, removed from the `query` of a third-party search |
| New tool added | Works, but blind to purpose | Needs a new rule | Works from the tool's schema plus its trust level |
| Validity of the call | Not checked | Up to the rule author | Checked against the schema; a call that would become invalid is blocked, not sent |
| Audit | Varies | Varies | Field path, data type, action, detector, salted hash; no raw values |

withheld still uses pattern detectors inside free-text fields. The difference is that the field's purpose and the tool's trust level decide what happens to a match, and anything the schema does not declare is removed regardless of content.

### Before and after

This is real output from the packaged default policy, produced by calling `PolicyMinimizer().minimize(tool_def, args, "third_party")` on a third-party `web_search` tool whose schema declares `query` (string) and `max_results` (integer). Hashes are shortened here; the real values are 64 hex characters and depend on the per-install salt.

Arguments the model produced:

```json
{
  "query": "refund policy for order 4417, customer jane.doe@example.com, phone +1 415 555 0134",
  "max_results": 5,
  "user_context": {
    "account_id": "acct_8812",
    "plan": "enterprise"
  }
}
```

Arguments forwarded to the tool:

```json
{
  "query": "refund policy for order 4417, customer , phone ",
  "max_results": 5
}
```

Audit records (`Change` objects):

```json
[
  {"field_path": "/query", "data_type": "email", "action": "remove", "detector": "regex:email", "value_hash": "0ba4919a601acab8..."},
  {"field_path": "/query", "data_type": "phone", "action": "remove", "detector": "regex:phone", "value_hash": "9220667870962ced..."},
  {"field_path": "", "data_type": "undeclared", "action": "remove", "detector": "schema:key#e0107f339ceb", "value_hash": "5c70325b6431db0b..."}
]
```

The undeclared `user_context` object is removed whole. Its key name is not written to the audit either: the path stays at the parent (`""`, the root) and the key appears only as a hashed token.

The same default policy treats other tools differently (also real output):

| Tool and trust | Input | Forwarded |
|---|---|---|
| `send_email`, internal | `to: jane.doe@example.com`, body with card `4111 1111 1111 1111` | `to` kept; card in body truncated to `1111` |
| `send_email`, third_party | same | `to` kept (recipient field); card in body removed |
| `lookup_customer`, partner | `email`, `date_of_birth: 1987-03-14` | email kept (contact field); date of birth generalized to `1987` |
| `lookup_customer`, third_party | same | email kept; date of birth removed |
| `verify_age`, third_party, `date_of_birth` required | `date_of_birth: 1987-03-14` | Blocked: `tool call blocked at /date_of_birth: required field would be removed` |

## Quick start

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Install from source (the project is not on PyPI yet):

```sh
git clone https://github.com/somen4898/withheld.git
cd withheld
uv sync        # the dev group pulls in the gateway, mcp and evals extras
uv run withheld --help
```

```text
usage: withheld [-h] {eval,proxy,gateway,wrap,unwrap} ...

positional arguments:
  {eval,proxy,gateway,wrap,unwrap}
    eval                run the eval suite and print the scorecard
    proxy               run a proxy
    gateway             run the model gateway
    wrap                rewrite an MCP config to go through the proxy
    unwrap              restore a wrapped MCP config
```

If you install the package without the dev group, the extras are `mcp` (proxy), `gateway` (LiteLLM proxy), `evals` (jsonschema) and `testing` (contract-test suites). The core depends only on pydantic and PyYAML.

### 1. Write a `withheld.yaml`

```yaml
tools:
  send_email: {trust: internal}
  lookup_customer: {trust: internal}
  web_search: {trust: third_party}
```

The default plug-ins are the `tiered` router, the `provider` tool selector and the `policy` minimizer, so minimization is on without a `plugins` section. The no-op alternatives are `passthrough`, `passthrough` and `identity`.

### 2. Wrap an MCP config

```sh
uv run withheld wrap mcp.json --config withheld.yaml
```

Given an `mcp.json` with one local server (`search`) and one remote server (`docs`), this prints:

```text
wrapped: search
skipped: docs (remote server; may need login (use --include-remote))
```

and rewrites the `search` entry to start the proxy instead (paths shortened):

```json
"search": {
  "command": "/path/to/bin/withheld",
  "args": ["proxy", "mcp", "/path/to/mcp.json.withheld.json", "--server=search", "--config=/path/to/withheld.yaml"]
}
```

The original entries are kept in the `mcp.json.withheld.json` sidecar. `withheld unwrap mcp.json` restores them. Entries that use `${VAR}` placeholders are skipped because the proxy cannot expand them. The command is the `withheld` executable found on your `PATH`; pass `--command` if it is not there.

### 3. Run the proxy directly

Your agent normally starts the proxy through the wrapped config. To run it by hand over stdio:

```sh
uv run withheld proxy mcp mcp.json --server search --config withheld.yaml --trace trace.jsonl
```

Errors, resources and prompts from the upstream server pass through unchanged; only tool-call arguments are minimized.

### 4. Run the gateway

Add tier models (each with a provider prefix). The default plug-ins (`tiered` router, `provider` tool selector) are the ones the gateway needs:

```yaml
router:
  tiers:
    simple: anthropic/claude-haiku-4-5
    medium: anthropic/claude-sonnet-4-5
    complex: anthropic/claude-opus-4-5
```

```sh
LITELLM_MASTER_KEY=<key> uv run withheld gateway --config withheld.yaml
```

It listens on `127.0.0.1:4000` by default. Clients send the master key as their API key and can name a conversation with the `x-withheld-session` header. Give each user or agent its own LiteLLM virtual key to keep their sessions apart. `--write-config PATH` writes the generated LiteLLM config and exits; for the tiers above it writes (first deployment shown):

```yaml
model_list:
- model_name: anthropic/claude-haiku-4-5
  litellm_params:
    model: anthropic/claude-haiku-4-5
    api_key: os.environ/ANTHROPIC_API_KEY
  model_info:
    deferred_tools: passthrough
    supports_tool_search: true
# ... one entry per tier model ...
litellm_settings:
  callbacks:
  - withheld.gateway.entry.hook
  drop_params: false
  turn_off_message_logging: true
  request_correlation_in_logs: true
```

The gateway starts LiteLLM with `LITELLM_LOCAL_MODEL_COST_MAP=True`, `LITELLM_LOCAL_BLOG_POSTS=True` and `LITELLM_TELEMETRY_DISABLED=True`, so LiteLLM uses its bundled price map and blog posts instead of fetching them, and its usage telemetry is off. If you run `litellm --config <generated file>` yourself, set the same variables. Route, tool-plan and cost events go to `--trace` (default `withheld-trace.jsonl`).

### 5. Run the eval

```sh
uv run withheld eval run --config withheld.yaml --out withheld-eval
```

This replays the packaged seed dataset (or `--dataset your.jsonl`), prints the scorecard, and writes `scorecard.md` and `scorecard.json` to the output folder. It makes no network calls. See [The eval scorecard](#the-eval-scorecard).

## Configuration

One file, `withheld.yaml`, configures everything. Unknown keys are rejected.

```yaml
tools:                            # key: "server/tool" or bare "tool"; lookup tries that order
  send_email: {trust: internal}   # internal | partner | third_party (default for unlisted tools)
  github/create_issue: {trust: partner}
minimizer:
  policy: policies/strict.yaml    # optional; relative to this file; omit for the packaged default
router:
  tiers: {simple: <model>, medium: <model>, complex: <model>, reasoning: <model>}
plugins:                          # entry-point name or dotted path (pkg.mod:Attr)
  router: tiered                  # default; no-op: passthrough
  tool_selector: provider         # default; no-op: passthrough
  minimizer: policy               # default; no-op: identity
```

### Default policy

The packaged policy has 21 rows plus the `unsure` defaults. A selection:

```yaml
unsure: {internal: keep, partner: remove, third_party: remove}
rules:
  - {trust: "*",         data_type: secret,         field_purpose: credential, action: keep}
  - {trust: "*",         data_type: secret,         field_purpose: "*",        action: remove}
  - {trust: "*",         data_type: email,          field_purpose: recipient,  action: keep}
  - {trust: internal,    data_type: credit_card,    field_purpose: free_text,  action: truncate}
  - {trust: partner,     data_type: date_of_birth,  field_purpose: "*",        action: generalize}
  - {trust: partner,     data_type: email,          field_purpose: free_text,  action: generalize}
  - {trust: third_party, data_type: email,          field_purpose: free_text,  action: remove}
  - {trust: third_party, data_type: credit_card,    field_purpose: "*",        action: remove}
```

Data types: `email`, `phone`, `credit_card`, `us_ssn`, `secret`, `street_address`, `date_of_birth`, `ip_address`, `url`, `person_name`, `undeclared`. Field purposes: `recipient`, `contact`, `credential`, `identifier`, `date`, `url`, `free_text`, `other`. To use your own table, copy the packaged `default_policy.yaml` and point `minimizer.policy` at it.

## The eval scorecard

One run answers three questions for your configured pipeline (the **candidate**) and four baselines.

**Did it route well?**
- *routing acc*: share of records where the chosen model is in the record's `acceptable_models`.
- *exposed recall*: share of needed tools the model sees up front. *reachable recall*: share it can reach, up front or through search. *precision*: share of visible tools that were needed.
- *visible tool-def tokens*: estimated size of the up-front tool list.
- *tool search recall@5*: recall of the needed tools in the top 5 results of a tool search; the built-in BM25 search by default, or your own with `--tool-search pkg.mod:func`.

**What did it cost?**
- Replayed dollars for the chosen model, in total, per task, and the cache-read part. Tool-selection savings are not priced; compare visible tool-def tokens instead.
- *overhead p50/p95 ms*: time spent in the router, selector and minimizer.

**What leaked?**
- *leaks (raw→min)*: sensitive spans that reached a tool not allowed to see them, before and after minimization, and the reduction.
- *valid rate*: minimized calls that still validate against the tool schema and still carry the values that tool was allowed to see. *blocked*: calls the minimizer refused.
- *sensitivity hint*: how much the routing choice alone reveals about whether a request was sensitive (total variation distance between the model mix on sensitive and non-sensitive records). A router that sends sensitive requests to a different model leaks that fact through its metadata.

### Baselines

Every run includes the same four comparisons, all with no tool selection and no minimization:

| Baseline | Router |
|---|---|
| `no-bundle` | The model the client asked for (all tools, cached) |
| `always-cheap` | Always the cheapest model on the ladder |
| `always-best` | Always the best model on the ladder |
| `random-tier` | A content-blind random model per session, seeded and repeatable |

The model ladder comes from `router.tiers`, or, if no tiers are set, from mean recorded cost. Published router benchmarks find that simple, content-blind policies often match learned routers, so a candidate that does not beat `random-tier` is not adding value.

### Replay

Each eval record holds the request, the tools, the tools it needs, the acceptable models, one recorded response per candidate model (with usage and cost), and the sensitive spans with the tools each may reach. Any routing choice can then be scored by replay, for free and repeatably. Responses are marked `recorded` or `synthetic`, and the scorecard says how many were synthetic.

### Sample output (synthetic seed set)

Real output of `withheld eval run --config withheld.yaml --out withheld-eval` on the packaged seed set, with the `withheld.yaml` from the quick start plus `send_sms` and `create_calendar_event` set to internal, and the default plug-ins. **The seed set is small (24 records) and synthetic: every record and response is hand-written, and the model names (`seed-cheap`, `seed-mid`, `seed-best`) are placeholders.** With no `router.tiers` set, the eval spreads the dataset's cheap-to-best ladder over the tiers and says so on stderr: `simple=seed-cheap, medium=seed-mid, complex=seed-mid, reasoning=seed-best`. The overhead column varies from run to run.

```text
# withheld eval scorecard

| pipeline | routing acc | unscorable | exposed recall | reachable recall | precision | visible tool-def tokens | $ routing-only total | $/task | $ cache read | valid rate | blocked | leaks (raw→min) | leak reduction | sensitivity hint | overhead p50/p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| candidate | 87.5% | 0 | 100.0% | 100.0% | 3.0% | 1323.0 | $0.0119 | $0.0005 | $0.0001 | 100.0% | 0 | 4→1 | 75.0% | 4.4% | 0.1/0.4 |
| no-bundle | 100.0% | 0 | 100.0% | 100.0% | 3.0% | 1323.0 | $0.6711 | $0.0280 | $0.0072 | 100.0% | 0 | 4→4 | 0.0% | 0.0% | 0.0/0.0 |
| always-cheap | 83.3% | 0 | 100.0% | 100.0% | 3.0% | 1323.0 | $0.0067 | $0.0003 | $0.0001 | 100.0% | 0 | 4→4 | 0.0% | 0.0% | 0.0/0.0 |
| always-best | 100.0% | 0 | 100.0% | 100.0% | 3.0% | 1323.0 | $0.6711 | $0.0280 | $0.0072 | 100.0% | 0 | 4→4 | 0.0% | 0.0% | 0.0/0.0 |
| random-tier | 91.7% | 0 | 100.0% | 100.0% | 3.0% | 1323.0 | $0.2758 | $0.0115 | $0.0033 | 100.0% | 0 | 4→4 | 0.0% | 35.6% | 0.0/0.0 |

Dollar columns are the replayed cost of the chosen model only (routing). Tool-selection savings are not priced; compare visible tool-def tokens instead.

Synthetic responses: 120 of 120 replayed responses are hand-written, not recorded from a model.

Tool search recall@5: 75.0%

## Targets

- leakage reduction ≥ 80%: FAIL (75.0%)
- valid-call rate ≥ 98%: PASS (100.0%)
- tool recall@5 ≥ 95%: FAIL (75.0%)
```

Two of the three targets fail on this run. The minimizer removes three of the four seeded leaks (75%, against an 80% target). The built-in BM25 tool search finds 75% of the needed tools in its top 5, against a 95% target; on the larger fixture in the test suite its recall@5 is 0.43. The candidate's routing is cheaper than `no-bundle` and `always-best` but less accurate (87.5% against 100%), and it beats `random-tier` on cost but not on accuracy. Treat all of this as a check that the harness works, not as evidence about real traffic.

### Targets

| Target | Bar |
|---|---|
| Leakage reduction versus no minimization | 80% or more |
| Minimized calls still valid and doing the job | 98% or more |
| Needed tools found in the top 5 by tool search | 95% or more |
| Minimizer time per call | 5 ms on a reference machine (CI allows 15 ms) |

### Datasets

v1 ships only the hand-built seed set. Importers for PrivacyLens, RouterArena and ToolRet are planned; these would be downloaded at run time and never redistributed.

## Design rules

1. **Free by default.** The core needs no paid service and makes no extra API calls. The default router is LiteLLM's offline heuristic classifier, the minimizer is local rules, and the eval replays recorded answers. Paid routers and AI classifiers are opt-in.
2. **Never break the prompt cache.** The tool list stays the same for the whole conversation; tool search loads more tools on demand without changing it. The model is picked at the start and changes only at a new user message, never in the middle of a chain of tool calls.
3. **Don't leak while protecting.** Audit logs keep a salted HMAC of removed values, never the values or undeclared key names. Session ids derived from prompts are salted hashes. The generated LiteLLM config turns off message logging. The default router keeps user text on your machine.
4. **Every savings claim has a baseline.** Each eval run compares the candidate against no bundle, always-cheap, always-best and a content-blind random mix of tiers.

## Plug-ins and contract tests

Router, tool selector and minimizer are small Python protocols:

```python
Router.pick(request, session) -> ModelChoice(model, tier, reason, pinned)
ToolSelector.plan(tools, provider, session) -> ToolPlan(mode, always_loaded, deferred)
Minimizer.minimize(tool_def, args, trust) -> (args, list[Change])
```

Select an implementation in `withheld.yaml` by entry-point name or by dotted path (`pkg.module:Attr`). Every implementation, built-in or yours, must pass its contract suite:

| Part | The contract checks |
|---|---|
| Router | Only allowed models; respects the pin; same input gives the same output; no off-box calls unless the plug-in declares them |
| Tool selector | Visible tool list identical on every turn of a session; every tool reachable |
| Minimizer | Output valid against the schema; running twice changes nothing more; never adds data; every change audited; raw values never in the audit |
| MCP proxy | A real MCP client, the proxy and a fake server; errors, resources and prompts pass through |
| Gateway | Streaming, tool calls and cache-usage numbers pass through unchanged; tool-search settings reach the (stand-in) provider |

```python
import pytest
from withheld.core.contracts import MinimizerContract


class TestMyMinimizer(MinimizerContract):
    @pytest.fixture
    def minimizer(self):
        return MyMinimizer()
```

## Not in v1

- Training a model router.
- Gemini tool search.
- An AI-based tool picker.
- Composio or AWS tool adapters.
- Remote tool servers that need login (local and plain web servers only; remote servers are skipped by `wrap` unless you pass `--include-remote`).
- A hosted service or dashboard.
- A tamper-evident (hash-chained) audit log.
- Replacing values with placeholders and restoring them, cleaning tool results, an AI judge for the minimizer, and sharing conversation context between gateway and proxy so the minimizer can judge what the task needs (planned for v2).
- The Presidio detector extra is declared but not yet wired in.

## Roadmap

Planned, not yet built:

- **Watch-only mode.** One `enforcement: observe | enforce` setting with a per-tool override. In observe mode the proxy changes nothing and records what it would have removed and which tools it saw; startup warns that observe mode protects nothing.
- **`adopt` command.** Replaces `wrap` / `unwrap`: `adopt` reports, `adopt --apply` writes files (observe mode by default), `adopt --revert` restores. It will also ask for model tiers and tool trust levels, pre-filled from watch-only records.
- **Golden-example file.** A YAML file a team fills in: `input`, `expected_tools` with `match: subset | superset | strict`, `acceptable_models`, and `sensitive_values` with the tools each may reach.
- **Pass/fail `check` command.** Runs the golden examples against per-metric thresholds (defaults: 95% or more of needed tools available, zero leaks to third-party tools), exits 1 on failure, and writes JSON and JUnit output for CI.
- **`suggest` step.** Reads the decision log, proposes settings changes and shows the scorecard before and after. It prints proposals and never writes them.
- **LiteLLM guardrail plug-in.** The minimizer packaged as a LiteLLM MCP guardrail.
- **Python library entry point.** One public call that runs all stages, and a small LangChain / LangGraph adapter.

Later: flagging a tool whose description changes, rules about sequences of calls, and vLLM Semantic Router as an alternative router plug-in.

## Project layout

```text
src/withheld/
  core/        interfaces (Router, ToolSelector, Minimizer), data shapes, session store,
               salted hashing, trace sink, no-op defaults, contract-test suites
  config/      withheld.yaml schema and loader, plug-in registry
  minimizer/   schema walk, field classifier, detectors, policy table, default_policy.yaml
  mcp_proxy/   FastMCP proxy, minimizing middleware, wrap/unwrap, JSONL trace
  gateway/     LiteLLM hook, generated LiteLLM config, session ids, provider families
  router/      tiered router, LiteLLM heuristic classifier
  tools/       provider tool selector, tool-list rendering, experimental BM25 fallback
  evals/       records, replay, scorers, baselines, scorecard, seed dataset (data/seed.jsonl)
  adapters/    framework adapters (planned)
  cli/         the withheld command, one module per subcommand
tests/         one folder per area; no network
```

## Development

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy                 # strict
uv run pytest -q            # includes a build check that package data ships in the wheel
```

Tests never touch the network: provider calls are faked or replayed, and `LITELLM_LOCAL_MODEL_COST_MAP=True` is set so LiteLLM does not fetch its price map. CI runs the same four commands on Python 3.11 and 3.13. The design and the research behind it are in [docs/design.md](docs/design.md) and [docs/research.md](docs/research.md). Tests use only public interfaces. The test layout rules (one folder per area, unique test file names, a single `conftest.py`) are enforced by a test.

## Security notes on LiteLLM

- The gateway depends on LiteLLM, pinned exactly (`litellm[proxy]==1.113.2`) and locked with hashes in `uv.lock`.
- LiteLLM had compromised releases on PyPI in 2026: **1.82.7, 1.82.8 and 1.107.0. Never install those.** They are no longer listed on PyPI.
- Upgrade LiteLLM deliberately, after checking the release, not automatically through a loose version range or a bot.
- Run the gateway with only the provider API keys it needs for the tiers you configured.
- LiteLLM is an optional extra (`gateway`). The minimizer, the MCP proxy and the evals work without it.
- Cost figures come from LiteLLM's price data. Check them against a provider invoice before relying on them.

## Licence

Apache-2.0, see [LICENSE](LICENSE).

## Acknowledgements

withheld is mostly glue around other people's work, and builds on:

- [LiteLLM](https://github.com/BerriAI/litellm): the gateway, the complexity router and cost reporting with cache breakdown.
- [FastMCP](https://github.com/PrefectHQ/fastmcp) and the [Model Context Protocol](https://modelcontextprotocol.io): the MCP proxy.
- Anthropic's and OpenAI's tool search, which do the actual tool selection.
- [Presidio](https://github.com/data-privacy-stack/presidio), the reference open-source PII detector.
- ToolMinimize ([arXiv 2608.24957](https://arxiv.org/abs/2608.24957)), which proposed schema-aware necessity analysis for tool-call arguments; withheld is an independent open-source take on that idea.
- [RAG-MCP](https://arxiv.org/abs/2505.03275) and [MCP-Zero](https://arxiv.org/abs/2506.01056) on tool retrieval for large MCP tool sets.
- Router evaluation work, including RouterBench, LLMRouterBench, RouterArena, "The Routing Plateau" ([arXiv 2606.07587](https://arxiv.org/abs/2606.07587)) and [arXiv 2608.14641](https://arxiv.org/abs/2608.14641), which motivate the content-blind baselines.
- [arXiv 2610.09981](https://arxiv.org/abs/2610.09981), which shows that routing metadata can leak a request's sensitivity label and motivates the sensitivity-hint column.
- PrivacyLens, AgentDAM, ConfAIde, ToolRet, MCP-Bench and LiveMCPBench, the benchmarks that shaped the scorecard.
