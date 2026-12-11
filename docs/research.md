# LLM model/tool routing, context minimization, and evals — landscape (Dec 2026)

Research date: 2026-12-11. Prices are per 1M tokens unless stated. "Unverified" = secondary source only.

## 1. Model routing — commoditized

### Managed

| Product | How it decides | Price | Independent result |
|---|---|---|---|
| Azure Foundry Model Router | Trained ML ranker over 45 models; Balanced/Cost/Quality; session affinity | ~$0.14/1M input routing fee + model (unverified; charged on cached tokens too) | Best-verified commercial: RouterArena 68.1% @ $0.54/1K vs Not Diamond 68.0% @ $9.34 |
| OpenRouter Auto Router | Decision model rates 11 aspects, policy weighs price/cache/benchmarks | No router fee; 5.5% on credit purchases | LLMRouterBench: −24.7% vs best single model |
| Not Diamond | Learned router, custom-trainable | $0.05/1M tokens routed | RouterArena #29, "frequently selects expensive models" |
| Requesty | Classifier once per conversation, pinned 60 min | 5% markup | none |
| AWS Bedrock Prompt Routing | Two models in one family only | $1/1K requests | none; effectively stagnant |
| Cloudflare / Vercel / Kong gateways | Rules (Kong: embedding-semantic) | free–5% | n/a |
| Martian, Unify | Dead as routers (pivoted) | — | — |
| Portkey | Acquired by Palo Alto Networks (May 2026); OSS gateway is rule-based | unclear | — |

### Open source

LiteLLM (complexity router beta: heuristic/LLM/JEV classifiers), RouteLLM (stale, RouterArena 47%),
LLMRouter (ulab-uiuc, 16+ methods), Aurelio semantic-router, vLLM Semantic Router (RouterArena #10,
77.3% @ $0.67/1K), Katanemo Plano + Arch-Router-1.5B, NVIDIA NeMo Switchyard (stage router driven by tool
activity — closest to tool-aware), Bifrost (rules only, µs overhead).

New decision models built for routing: TypeSafe Jev (~$0.042/1M input, output free, unverified),
Cloudflare Clef/Clef-flash (Apache-2.0, ~39 ms median). LangChain 1.5 ships `ModelRouterMiddleware` on these.

### What the benchmarks say

- RouterBench, LLMRouterBench (ACL '26), "The Routing Plateau" (2606.07587): **tuned kNN matches or beats
  learned routers**; best routers add ≤4 points over the best single model; oracle sits ~20 points higher.
- arXiv 2608.14641: gains "track selected-tier composition" — a content-blind "always mid-tier" policy
  matched Aurelio on 3/4 benchmarks. **Any savings claim needs a content-blind baseline.**
- Commercial routers "fail to reliably outperform a simple baseline" (LLMRouterBench).

**Conclusion: building another model router is not a viable product.**

## 2. Tool routing — solved at the API layer

All three frontier APIs now share one pattern: send all tools with `defer_loading: true`, model calls a
`tool_search` tool, discovered definitions are appended inline (prompt cache preserved).

| Provider | Mechanism | Savings | Price |
|---|---|---|---|
| Anthropic | regex/BM25 tool search, or custom search returning `tool_reference`; up to 10K tools | 55K → under 15% (8.7K of 77K) tokens; Opus 4.5 MCP eval 79.5% → 88.1% | no separate meter |
| OpenAI (Responses, gpt-5.4+) | `tool_search` + namespaces; hosted or client-side | not published | not listed |
| Google Gemini (preview, Nov 2026) | Tool Retrieval, same pattern | — | unverified |

Gateways: AWS AgentCore ($0.025/1K searches, $0.02/100 tools indexed/mo), Composio (search free), Cloudflare
MCP portals (52 tools 9.4K → 600 tokens), Docker MCP Gateway (per-server, free). LangChain
`LLMToolSelectorMiddleware` (extra LLM call), `ProviderToolSearchMiddleware` (wraps native search),
`langgraph-bigtool` (exists, maintenance unclear).

### The caching trap — why a naive DIY tool router costs *more*

Anthropic: modifying tool definitions invalidates the **entire** cache (tools, system, messages). A router
that rewrites the `tools` array per request (LLMToolSelector, gateways returning a filtered `tools/list`)
re-pays the full prefix at the 1.25× cache-write premium every turn.

Worked example (Opus 5.5, $4/1M input, 55K tokens of tool definitions):

| Strategy | Tool-def cost per turn |
|---|---|
| Send all tools, uncached | $0.220 |
| Send all tools, cached (0.05× read) | $0.011 |
| Naive per-request filter → 8K tokens, cache broken each turn (1.25× write) | $0.040 + selector call |
| Native tool search (`defer_loading`) | ~$0.002–0.004 + discovered defs |

So dynamic filtering is not mainly a dollar win once caching works; it is an **accuracy** win (selection
degrades past ~30–50 tools) and a context-window win. Any framework must emit `defer_loading` /
`tool_reference`, never rewrite the prefix.

## 3. Context minimization / privacy — the real gap

| Product | Tool args/results? | Minimizes to task need? | Price |
|---|---|---|---|
| Presidio | via wrappers | No — regex/NER/checksum | OSS |
| LLM Guard | — | No | archived Jul 2026 |
| Lakera Guard | what you send it | No — detection/blocking | free 10K req; quote |
| Private AI, Nightfall | yes (Nightfall Premier) | No — DLP patterns | quote |
| Skyflow | MCP data layer | Tokenize + policy | enterprise quote |
| StackOne | yes, in and out | Partly — hand-written per-tool field rules + "semantic rules" | not public |
| Protecto | yes | Partly — per-agent/tool detokenization policy | ~$250/mo (unverified) |
| LangChain PIIMiddleware | results opt-in; args via stream | No — regex detectors | OSS |
| NeMo Guardrails, guardrails-ai | rails | No | OSS |

**No product today derives "what this tool needs" from the tool's schema and the task.** That exists only in
research:

- **ToolMinimize** (arXiv 2608.24957, Aug 2026): middleware rewriting tool-call args via schema-aware
  necessity analysis (remove/generalize/substitute/truncate). 81–92% privacy-cost reduction at 100% task
  validity on 307 live calls, median 1.77 ms, no LLM in the loop. 81–88% of agent tool calls over-share;
  36–76% still do with privacy prompts. **No code released.**
- CAPID (local 3–8B model keeps task-relevant PII, redacts the rest), PlanTwin (plan over de-identified
  twin, <2.2% utility loss), AgentDAM (data-minimization benchmark for web agents), PrivacyLens (GPT-4 leaks
  25.7% with privacy prompts), ConfAIde, TOP-R (>92% leakage when tool outputs combine).
- arXiv 2610.09981: **routing metadata itself leaks** the sensitivity label — a router design concern.

## 4. Evals — nobody combines the three axes

| Axis | Existing assets |
|---|---|
| Model-routing quality/cost | RouterBench (AIQ), RouterEval, RouterArena (live board; data Apache-2.0 per its GitHub repo), LLMRouterBench, TwinRouterBench (agentic), smartroute-bench |
| Tool selection among many | ToolRet (43K tools, NDCG/recall@k), MCP-Bench (distractor servers), LiveMCPBench (retrieval ≈ half of failures), MCP-Zero set; BFCL irrelevance split |
| Privacy leakage | AgentDAM, PrivacyLens, ConfAIde, ToolMinimize metrics, AgentLeak |
| Platforms | Promptfoo (tool-call-f1, trajectory; MIT, OpenAI-owned), Phoenix (tool selection judge), DeepEval (ToolCorrectness), Inspect (custom scorers), LangSmith/Braintrust/Langfuse (generic) |

Closest combined work: vLLM Semantic Router already combines routing quality with cost replay, but has no
leakage axis. LLM-Redactor covers privacy + cost, not routing correctness. Intelligent Context Routing lists
exactly "routing accuracy, token efficiency, PII leakage rate" — as a pattern page, no code.
**No harness scores routing correctness + cost + leakage per request.**

## 5. Token cost of building it yourself

Per-decision overhead (1K-token prompt, 20-token output for LLM selectors; 500 tokens for embeddings):

| Decision method | $/request | Latency |
|---|---|---|
| Deterministic / schema rules (ToolMinimize-style) | $0 | ~2 ms |
| Local classifier (ModernBERT) / kNN over cached embeddings | ~$0 | 1–25 ms |
| Embedding call (text-embedding-3-small, voyage-4-lite) | ~$0.00001 | network RTT |
| Decision model (Jev, Clef-flash) | ~$0.00004–0.00009 | 40–500 ms |
| Cheap LLM (Haiku 5.5, gpt-6-luna) | ~$0.00011 | 200–800 ms |
| Bedrock router | $0.001 | — |
| Azure routing fee (50K-token agent turn) | ~$0.007 | — |
| Gateway markups (OpenRouter/Requesty/Cloudflare credits) | 5–5.5% of spend | — |

Against a single 50K-token frontier turn (~$0.20 uncached, ~$0.01 cached), a deterministic or embedding
layer is noise; a cheap-LLM layer is ~1%. **The real cost risk is breaking the prompt cache**, not the
routing decision. Building in-house is not inherently more expensive than buying — markups and Azure-style
per-token fees are usually more.

## 6. Verdict

- Model router: **don't build** — commoditized, and kNN ≈ learned routers.
- Tool selection: **don't build** a selector — delegate to native `tool_search`; at most a portable adapter
  (custom search backend returning `tool_reference`) for non-native setups.
- **Build**: (a) open-source schema-aware per-tool context minimization (ToolMinimize has no code; products
  only do regex or hand-written rules), and (b) a unified eval harness scoring routing correctness, cost,
  and leakage together, with content-blind and oracle baselines built in. Ship as a framework-agnostic
  Python library + MCP proxy, with thin LangGraph/LangChain middleware adapters.
