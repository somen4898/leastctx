# withheld design

*Sections 1–9 are the short read; the appendix holds the interfaces, data formats and targets.
Research behind it: [`research.md`](research.md).*

## 1. What it is

A free, open-source Python bundle that sits between any AI agent and the models and tools it uses. It does
four jobs:

1. **Pick the model** for each conversation — mostly by configuring LiteLLM, which already does this well.
2. **Show the model only the tools it needs** — mostly by switching on the providers' own tool search.
3. **Strip each tool call down to the data that tool needs** — this is built here; no product ships it.
4. **Measure all of it** — routing quality, cost and privacy leakage in one scorecard. Also built here;
   no existing harness combines the three per request.

Every part is a plug-in. The defaults are free; paid routers and services are optional, at the user's choice.

**Terms used below**
- *Prompt cache* — the provider's discount (up to 95%) for re-reading a prompt that hasn't changed.
- *MCP* — the standard way agents connect to tools. An *MCP proxy* sits between the agent and its tools.
- *Gateway* — a server the agent sends its model requests to instead of calling OpenAI/Anthropic directly.
- *LiteLLM* — the most-used open-source gateway; it already routes between 100+ model providers.
- *Contract test* — a test every plug-in must pass, so swapping one plug-in for another can't break things.
- *Replay* — re-running evals against recorded model answers, so they're free and repeatable.

## 2. Rules that decide the hard calls

1. **Free by default.** The core needs no paid service and makes no extra API calls.
2. **Never break the prompt cache.** The tool list the model sees stays the same for the whole conversation;
   tool search loads extra tools on demand without changing it. The model is picked at the start and may
   change only at a new user message — never mid-way through a chain of tool calls (that also breaks the
   calls themselves).
3. **Don't leak while protecting.** Audit logs keep a keyed fingerprint of removed values, never the
   values. The default router keeps user text on your machine; paid routers that read the text are opt-in.
4. **Every savings claim comes with a comparison** against: no bundle with all tools cached; always the
   cheap model; always the best model; and a random mix of tiers.

## 3. How it plugs into an agent

The agent changes two settings:

- **Model URL → the gateway** (LiteLLM plus withheld's hook). Model choice and tool-search setup happen here.
- **MCP config → the proxy.** One command, `withheld wrap mcp.json`, rewrites an existing config
  (and `withheld unwrap` restores it). Tool calls get minimized here before they reach the real tool.

Python users can call the same pipeline as a library instead. A LangChain/LangGraph adapter is planned.
One file, `withheld.yaml`, configures everything.

## 4. The four parts

### 4.1 Model router — LiteLLM does the work

- **Default:** a tiered router that uses the rule-based classifier from LiteLLM's "complexity router". It
  sorts each request into simple / medium / complex / reasoning and sends it to the model you assigned to
  that tier. The classifier uses simple rules, no API calls. Conversations stay on the same model.
- **What withheld adds:** a model may change only at a user message and only when the new tier is clearly
  different; plus the scoring that tells you if routing is paying off.
- **Optional:** paid routers. OpenRouter Auto and Azure Model Router work through LiteLLM settings alone;
  Not Diamond would need a small adapter. LiteLLM's AI-based classifiers are also optional (they cost money
  and send text off your machine). Users can plug in their own classifier.
- **Watch-out:** LiteLLM marks the complexity router as beta, so the LiteLLM version is pinned and tested.

### 4.2 Tool selector — the providers do the work

The model always sees the same short list; everything else is "load on demand":

| Provider | What happens |
|---|---|
| Claude | Claude's built-in tool search. |
| OpenAI (gpt-5.4 and newer) | OpenAI's built-in tool search. |
| Others | The tool list passes through untouched (cache-safe, not trimmed). |
| Opt-in: own search | A fixed `search_tools` + `call_tool` pair backed by BM25 keyword search. Built and tested as a library piece, but off by default: in the default setup nothing can execute `call_tool` across tool servers (each proxy sees one server). Returning Claude's own tool references from it is deferred. |

Small tool sets (20 or fewer) pass through untouched — search doesn't pay off there.

From the docs check: Gemini's tool search is preview-only and not reachable through LiteLLM, so it's out of
v1. LiteLLM silently strips the "load on demand" flag unless told otherwise, so the gateway always sets it.
LiteLLM also has an "emulate" mode similar to the fallback; the fallback is only worth keeping if it clearly
beats it (see appendix).

### 4.3 Minimizer — the main new piece

In v1 the proxy sees the tool call but not the conversation, so it judges what a tool needs from the tool's
own definition:

1. **Drop anything the tool didn't ask for** — arguments not in the tool's definition.
2. **Work out what each field is for** — from its name, type, format (email, date, URL) and description.
3. **Scan free-text fields for sensitive data** — emails, phone numbers, ID numbers, cards, addresses, keys.
4. **Apply the policy table** — tool trust level × data type × field purpose → keep, generalize (exact date →
   month), shorten, or remove.

Example: an email address in the `to` field of a send-email tool stays. The same address inside the `query`
of a third-party web search is removed.

- **Trust levels:** internal, partner, third-party, set per tool in `withheld.yaml`. Unlisted tools count
  as third-party.
- **When unsure:** third-party tools — remove the data; internal tools — keep it and log it. Configurable.
- **Detectors:** built-in rules by default. Presidio (a popular open-source PII detector, now community-run)
  is an optional extra because it pulls in a ~500 MB language model.
- **Speed:** aims for under 5 ms per call, no API calls.
- **Later (v2):** swapping values for placeholders and restoring them; cleaning tool results; an optional AI
  judge; sharing conversation context between gateway and proxy so "what the task needs" can be judged too.

### 4.4 Eval suite — routing, cost and leakage together

One run, one scorecard, three questions:

- **Did it route well?** Right model for the request? Did it expose the tools the task needed, and not extras?
- **What did it cost?** Real dollars per task including cache discounts, plus the bundle's own overhead
  (LiteLLM already reports cost with the cache breakdown; withheld reads it).
- **What leaked?** How often sensitive data reached a tool that shouldn't see it; whether minimized calls
  still do their job; and whether the routing choice itself hints at how sensitive a request was.

Every run includes the four comparisons from rule 4.

**Free and repeatable:** each test prompt is recorded once against every candidate model, so any routing
choice can be scored by replay at no cost. Live runs are opt-in with a hard dollar cap.

**Data:** a hand-built seed set (no licence issues); PrivacyLens (free licence) for privacy; RouterArena
(Apache-2.0 per its GitHub repository) and ToolRet downloaded at run time rather than redistributed;
AgentDAM optional only (non-commercial licence, needs a web-environment setup).

## 5. Testing

- Contract tests for every part (listed in the appendix), which any plug-in — built in or a user's — must pass.
- No internet in CI: API calls recorded once and replayed. A small live test is opt-in.
- Tests use only public interfaces. Typed, linted, run on GitHub Actions.

## 6. Roadmap

Planned, not yet built:

1. **Python-library entry point** — one public pipeline call that runs all stages (§3).
2. **Observe mode** — one global `enforcement: observe | enforce` setting with a per-tool override. The proxy
   changes nothing in observe mode and records what it would have removed and which tools it saw; those
   records are marked, and startup warns that observe protects nothing.
3. **Adopt command** — `wrap`/`unwrap` become `adopt` (report only), `adopt --apply` (writes files, observe by
   default) and `adopt --revert`; it asks for model tiers and tool trust levels (pre-filled from observe
   records) and writes `withheld.yaml`.
4. **Golden examples** — a YAML file a team fills in: `input`, `expected_tools` with
   `match: subset | superset | strict`, `acceptable_models`, `sensitive_values` with the tools each may reach.
5. **`check` command** — runs the golden examples with per-metric thresholds (defaults: ≥ 95% of needed tools
   available, zero leaks to third-party tools); exit code 1 on failure, JSON and JUnit output.
6. **`suggest` command** — reads the decision log and prints proposed settings changes with the scorecard
   before and after. It never writes them; a person applies them.
7. **Prerequisites page** — a one-page checklist: a fitting agent, models by tier, trust per tool, optional
   golden examples.
8. **Scoring honesty** — a model missing from the price table is charged the top price; a router never sees
   recorded scores.
9. **LiteLLM guardrail** — the minimizer also ships as a LiteLLM MCP guardrail plug-in (MIT core only).

Out of v1:
- A tamper-evident (hash-chained) audit log.
- Re-checking an edited policy against past logs — the logs hold hashes, not values, by design; golden
  examples do this job.
- A rule-expression language (CEL/OPA) — the policy table is enough.
- Depending on agentevals or promptfoo — the match modes are small; JUnit covers CI.

Later: flagging a tool whose description changes; rules about sequences of calls (needs conversation
context); a ContextForge plug-in; vLLM semantic-router as an alternative router plug-in.

## 7. What it costs

- **Running the bundle:** about $0 per request in default mode. Optional AI classifiers ≈ $0.0001 per
  request (estimate, using today's cheapest models).
- **Recording eval data:** recording the seed set against cheap models ≈ under $5. A frontier-model
  benchmark run ≈ $10–50.
- **Versus paid alternatives:** OpenRouter/Requesty take ~5% of everything you spend; Azure's router charges
  per token even on cached input. The default setup adds nothing.

## 8. Not in v1

Training a router; Gemini tool search; an AI-based tool picker; Composio or AWS tool adapters; remote
tool servers that need login (local and plain web servers only); a hosted service or dashboard.

## 9. Risks

- LiteLLM's router is beta and its defaults strip tool-search flags → pinned version, explicit settings, tests.
- A gateway hook might not be able to set up tool search through LiteLLM → this was tested first with a spike;
  the fallback plan was to set up tool search in the library and adapter and have the gateway only route models.
- The minimizer could break tasks → "still does the job" is a release gate (see targets below).
- Provider tool-search APIs keep changing → thin adapters behind contract tests.
- Agents that don't send a conversation ID → one is derived from the system prompt plus first message.

---

## Appendix — interfaces, formats and targets

**Basics:** Python ≥ 3.11, package `withheld`, `src/` layout:
`core/ config/ evals/ minimizer/ mcp_proxy/ gateway/ router/ tools/ adapters/ cli/`. Plug-ins register via
Python entry points or a dotted path in `withheld.yaml`.

**Interfaces:**
- `Router.pick(request, session) -> ModelChoice{model, tier, reason, pinned}`
- `ToolSelector.plan(tools, provider, session) -> ToolPlan{mode: native|fallback|passthrough, always_loaded, deferred}` — computed once per session.
- `Minimizer.minimize(tool_def, args, trust) -> (args, list[Change])`
- `Change{field_path, data_type, action: keep|generalize|truncate|remove, detector, value_hash}` — `value_hash`
  is HMAC-SHA256 with a per-install random salt stored in the user config dir.
- `TraceEvent{session_id, stage, timestamp, payload}`, OpenTelemetry-compatible.
- `request` = OpenAI chat-completions body + `session_id`.
- Session state: in memory by default; pins expire after 60 min idle.

**Policy table:** YAML rows `{trust, data_type, field_purpose, action}` with a wildcard `*`; first match wins.
Ships with ~20 default rows (e.g. `third_party, email, free_text, remove`; `internal, email, recipient, keep`;
`partner, date_of_birth, *, generalize`).

**Eval record (JSONL):** `id, messages, tools, expected_tools, acceptable_models,
responses{model: recorded_output, usage, cost}, sensitive_spans[{text, data_type, allowed_tools}]`.

**Targets on the seed set:**
- Minimizer: ≥ 80% less leakage than no minimization, with ≥ 98% of calls still valid and doing the job.
- Tool selection: ≥ 95% of needed tools found in the top 5.
- Keep the own fallback only if it beats LiteLLM's emulate mode by ≥ 5 points of that recall, or uses
  ≥ 20% fewer tokens at equal recall.
- Minimizer speed: 5 ms on a reference machine; CI test allows 15 ms.

**Contract tests:**
- Router: only allowed models; respects pin; same input → same output; no off-box calls unless allowed.
- Tool selector: visible tool list identical every turn of a session; every tool reachable.
- Minimizer: output valid against schema; running twice changes nothing more; never adds data; every change
  audited; raw values never in the audit.
- MCP proxy: real MCP client ↔ proxy ↔ fake server; errors, resources and prompts pass through.
- Gateway: streaming, tool calls and cache-usage numbers pass through unchanged; the tool-search settings
  reach the provider.

**API notes (checked Dec 2026):** litellm ≥ 1.113 (`async_pre_call_hook`, `CustomRoutingStrategyBase`,
`auto_router/complexity_router` with `classifier_type`, `session_affinity`; per-deployment
`model_info.deferred_tools`; cost in `cost_breakdown` incl. `cache_read_cost`/`cache_creation_cost`).
fastmcp 4.x (`create_proxy`, `Middleware.on_call_tool`). Anthropic `tool_search_tool_bm25_20251119` and
client-returned `tool_reference` blocks (one tool must stay non-deferred; deferred tools can't carry
`cache_control`). OpenAI `tool_search` with `execution: "client"`. LangChain 1.6 `AgentMiddleware`
(`wrap_model_call`, `wrap_tool_call`). Presidio is now at github.com/data-privacy-stack/presidio.
