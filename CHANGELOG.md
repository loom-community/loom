# Changelog

All notable changes to LOOM are documented here.

## Unreleased

- Align agent `task` shape between static validation and the runner. The runner
  accepted a plain-string task (resolving it like a constant) while `AgentConfig`
  rejected it as not a `ValueRef`; it also silently stringified illegal shapes
  (numbers, lists, non-`ValueRef` dicts) that validation rejected. Per design
  §5.2/§6.3 `task: ValueRef`, with a plain string treated as a `{"$const": ...}`
  shorthand (the same scalar-constant convenience the shared resolver gives node
  inputs). `AgentConfig.task` now coerces a plain string to a constant `ValueRef`,
  and the runner enforces the shared `AgentTask` (`ValueRef | str`) shape,
  failing closed with `invalid_agent_task` on illegal shapes. Legal string and
  `$const`/`$template`/`$state`/`$node`/`$artifact` tasks pass both sides
  (including nested subworkflows); illegal shapes are rejected by both.
- Fix nested `subworkflow` runs with an **undeclared** child budget stopping at
  depth ≥ 2: the child's rolled-up usage was settled against the subworkflow
  activation's single-step reservation, so any child using more than one step
  raised `budget exceeded: steps`. Per `spec/budget-semantics.md` an unset budget
  dimension is unbounded and actual child usage rolls up subject to the parent's
  hard limit, not the activation reservation. `BudgetLedger.settle` gains a
  `check_reserved` flag (default unchanged); the child roll-up settles with
  `check_reserved=False`, keeping the hard-limit check. Declared and undeclared
  nesting now both complete at depths 1/2/3 (used = depth + 1 steps), hard limits
  still stop structurally, and state isolation is unchanged.
- Fix nested `subworkflow` child specs bypassing boundary validation: a parent
  spec could pass `SpecBoundary.check` while embedding a child with unknown node
  types, unreachable nodes, disallowed node types, or structure-limit violations,
  and the child would execute. Static `validate()` now recurses into embedded
  `spec_ref`/`spec` children (reporting violations under a prefixed
  `nodes.<id>.spec_ref.…` path), and `SpecBoundary` applies `allowed_node_types`
  and `max_nodes`/`max_edges` across the whole spec tree, so an invalid child is
  rejected fail-closed even when the parent's own structure is legal (nesting
  depths 1/2/3 covered; valid nested children unaffected). Added a shared
  `parse_embedded_spec` helper for embedded child specs. The low-level `Runner`
  remains an unvalidated executor for both parent and child alike; the boundary
  is the gate.
- Fix loop nodes silently ignoring declarative bodies: the schema accepts
  `loop.body` as a subgraph reference (IR design §5.3/§6.5/§9.6), but the runner
  only executed callable bodies, so a schema-legal dict/str body completed with
  `{"rounds": N}` while never running — no state writes, no child journal events.
  A declarative body now executes as an isolated child subgraph once per round:
  an embedded `WorkflowSpec` dump (dict) or a registered workflow name (str,
  registry kind `workflow`). Only declared `carry` fields cross rounds and are
  written back to the parent state at loop completion (journaled, and bounded by
  the node's `writes` declaration); `until` is evaluated at the end of each round
  against the parent state plus carried fields. Child budget usage rolls into the
  parent ledger through a per-round envelope (reserved before execution, actual
  settled, unused released), so parent hard limits stop the loop before dispatch.
  A child that fails/stops/pauses propagates its status to the parent. Invalid
  body shapes (non-spec dict, list, number, unregistered name) and statically
  invalid child specs now fail closed with a terminal `invalid_loop_body` /
  `unregistered_capability` error instead of silent success. Static validation
  also rejects `carry` fields that are not declared state or exceed the node's
  `writes`. Empty `{}` bodies and runtime callable bodies keep their prior
  behavior (callables remain a non-serializable runtime convenience).
- Extend the `SpecBoundary` static marker gate to the remaining model-visible
  metadata/reference surfaces, classified by zero-key flow evidence
  (`docs/design/loom-governance-marker-surfaces-20270102.md`, pinned by
  `tests/workflow/test_marker_surface_flow.py`). Now scanned fail-closed:
  agent `task` `$artifact` references (the runner stringifies the whole ref —
  id, `media_type`, `sha256`, bytes — into the task text sent to the model),
  agent `inputs["task"]` literal carriers (`$const` / `$template` / string),
  and llm `inputs["prompt"]` literal carriers (resolved inputs override
  `config["prompt"]`; a `$const` dict contributes its `user` field). Proven
  unreachable surfaces are deliberately **not** scanned, with evidence and
  regression pins instead: `$state` / `$node` identifiers (only resolved
  runtime values reach the prompt, never the identifiers),
  `config["model"]["name"]` (capability routing / request `model` field, never
  `messages`; an unregistered name fails terminally before downstream nodes),
  `spec.metadata` and `spec.extensions` (never read by the runner; opaque spec
  hash only), llm prompt-slot `$artifact` / `$const` dicts without `user`
  (render as empty prompt text), and agent inputs keys other than `task`.
- Add a minimal literal-brace escape to `$template`: previously there was no way
  to output a literal `{{` (any `{{...}}` was interpolated). A backslash now escapes
  the two delimiters and itself — `\{{` → `{{`, `\}}` → `}}`, `\\` → `\` — emitted
  verbatim and never re-interpolated; only these three are escapes, any other
  backslash stays literal. Unescaped `{{path}}` / `{{path | json}}` behavior is
  unchanged. Design §6.3 updated to document the convention (none was promised before).
- Docs: clarify that the `$template` `inputs.` namespace is the **run-level input
  contract** (design §6.1, written into state at run start), not a node's sibling
  mapped inputs. The §6.3 example juxtaposed a sibling `limit: {$const: 20}` with
  `{{inputs.limit}}`, which read as a sibling reference; the example comment and a
  new namespace bullet now state that `{{inputs.X}}` resolves run-level inputs
  (equivalently `{{state.X}}`, since inputs are written to state) and that sibling
  mapped inputs are not a template namespace. **No behavior change** — this was
  adjudicated not-a-defect; characterization tests pin the existing behavior.
- Implement the `{{path | json}}` template filter promised by design §6.3 but
  previously unimplemented (it silently rendered `""`, as did any unknown filter).
  `| json` now serializes the resolved value with
  `json.dumps(value, ensure_ascii=False, sort_keys=True)` — non-ASCII stays readable,
  key order is deterministic — replacing the default `str()` stringify for that
  placeholder. A missing key still resolves to `""` and the filter applies uniformly
  (`json.dumps("") == '""'`). Only `json` is a known filter; any other filter name
  (including chained filters) raises `ValueError` instead of being silently swallowed.
  No-filter `{{path}}` keeps the existing `str()` behavior.
- Fix `$template` placeholders never rendering: `resolve_ref`'s interpolation
  regex used doubled backslashes (`r"\\{\\{..."`), which match literal backslashes,
  so `{{...}}` was never substituted on any path (node `inputs` mappings and agent
  `task`). The pattern now uses single backslashes and interpolates over the
  documented `state.` / `inputs.` namespaces (design §6.3): one namespace prefix is
  stripped, lookup is in the merged inputs+state context, a missing key renders as
  `""` and non-strings are stringified with `str()`. Node outputs remain referenced
  via `$node`, not a template namespace. (The `{{path | json}}` filter is implemented
  in the entry above.)
- Fix agent node execution crashing on a literal/reference `task`: the runner
  resolved `config["task"]` by special-casing only `$state` and passing any other
  dict to `state.get(...)` as a key, so a schema-legal `task` of `{"$const": ...}`,
  `{"$template": ...}`, `{"$node": ...}` or `{"$artifact": ...}` raised
  `TypeError: unhashable type: 'dict'` (terminal node failure). Agent `task` is now
  resolved with the shared `resolve_ref` resolver — the same one used for
  `node.inputs` — so every legal `ValueRef` shape resolves instead of crashing,
  including inside nested subworkflow children. `$state` resolution is unchanged.
- Fix subworkflow child runs losing the parent `Registry`: the child `Runner` was
  built without `self.registry`, so every nested child got a fresh registry of
  no-op stubs and parent-registered custom models/agents/tools were either
  `unregistered_capability` (zero calls) or, on a name collision with a default
  stub such as `scripted`, a silent no-op (`completed` with zero model calls).
  The child now inherits the parent registry, matching the fork/resume path.
- Fix `SpecBoundary` static gate missing literal text in agent node `task` and in
  nested subworkflow specs: the boundary scanned only top-level `config["prompt"]`,
  so a candidate carrying a sealed marker or forbidden instruction in an agent
  `task` (`$const` / `$template`), or inside a subworkflow `spec_ref` child node,
  passed with `constitutional_violations=0`. Agent task literal carriers now go
  through the same forbidden-instruction and sealed-marker checks as `prompt`, and
  the prompt/tool scan recurses into subworkflow `spec_ref` children (the runner
  executes them, so their inner llm/agent text is model-visible). `$state` /
  `$node` identifiers are still not scanned (runtime-resolved, never echoed);
  `$artifact` task references are scanned by the entry above. Skill `args`
  (tool-input data) and inert loop `body` text are not model-visible prompt slots.
- Parameter-based model/agent initialization: `OpenAICompatibleModel` now accepts
  optional `base_url`/`api_key`/`model` (explicit arguments win; omitted fields
  fall back per-field to `LOOM_MODEL_BASE_URL`, `LOOM_MODEL_API_KEY` then
  `OPENAI_API_KEY`, `LOOM_MODEL`, then the previous defaults). `from_env()` is
  unchanged. Harness presets (`simple_agent`, `deep_agent`, `research_agent`,
  `coding_agent`) accept `model` as an instance (unchanged), a model name, or
  omitted, plus optional `api_key`/`base_url`; a missing key or credentials
  combined with a model instance raises a clear `ValueError`. Keys stay out of
  the journal and logs; streaming usage, tool-call, and `prepare` behavior are
  unchanged.

## 0.0.13 — 2026-12-26

- Add `loom.workflow.governance`: a runtime-enforced self-modification boundary
  (`SpecBoundary`, `MutationPolicy`, `SealedEval`). Any candidate `WorkflowSpec`
  mutation must pass the boundary — static validation, immutable-field rejection,
  budget reservation before calls, journaled submission, and named-human promotion.
  Evolution algorithms live outside the runtime and cannot bypass it.
- RSI evolution engine extracted to the standalone `loom-evolve` package
  (Apache-2.0, depends on `loom-runtime`); the framework keeps governance mechanism
  only. Decision record: `docs/design/loom-rsi-three-layer-split-20261225.md`.

## 0.0.12 — 2026-12-25

- Fix `MCPClient.connect()` raising `RecursionError` when a stdio MCP
  server cannot start (e.g. missing script): the reconnect path no longer
  re-initializes recursively, and startup failures now raise `MCPError`
  with the command/script path and exit reason. Normal connect and
  reconnect behavior is unchanged.
- Add `loom.extensions.multiagent`: four governed team shapes over the same
  core loop — `supervisor_team` (orchestrator-workers via `delegate_<worker>`
  tools), `handoff_team` (swarm-style peer routing via `transfer_to_<peer>`),
  `pipeline_team` (sequential stages), and `parallel_team` (concurrent
  fan-out with a reducer or judge agent). Every team shares one hard-budget
  ledger (worker usage reconciled exactly once) and one append-only journal;
  workers are read-only by default and write tools stay behind the normal
  approval pause/resume contract (example 11).

## 0.0.11 — 2026-12-24

- Downstream-migration capabilities (all default-off or additive; 0.0.10
  behavior unchanged): the OpenAI-compatible streaming branch now requests
  `stream_options={"include_usage": true}` so compatible providers
  (DeepSeek/Qwen/Bailian) report final usage, which settles into
  `LoopResult.usage`; `tool:completed` events keep the distilled `result`
  summary and add `raw_result` with the full tool output (journal unchanged);
  `AgentLoop(continue_on_tool_error=True)` converts tool exceptions into a
  `{"ok": false, "tool": ..., "error": ...}` JSON envelope tool message and
  lets the conversation continue (budget stops still terminate);
  `Budget(total_tool_calls=N)` caps the total number of tool calls across
  all tools, stopping with `total_tool_calls_exceeded` and counting child
  ledgers into the parent cap; all `loom.harness.*` presets accept
  `prepare=` and forward it to the governed loop.

## 0.0.10 — 2026-12-22

- Production-migration fixes: OpenAI-compatible adapter streams token chunks
  by default and is stateless (tool-call history carried in messages with
  call ids, safe for concurrent requests on one model instance);
  agent.run_stream yields live run events; tools declaring a context
  parameter receive the RunContext (never model-visible, for per-user
  isolation); presets accept context= and journal=; CoreJournal accepts a
  sink callback for persistence; core loom.simple_agent warns in favor of
  loom.harness.simple_agent.

## 0.0.9 — 2026-12-22

- Middleware ablation fixes (bench/ABLATION-RESULTS.md): approved exact tool
  payloads are no longer re-deferred for approval; summarization protects the
  first user instruction and exposes read_offloaded_history; the loop ships a
  builtin read_artifact paging tool for offloaded tool results; sandbox
  run_command defaults cwd to the workspace and write_file resolves relative
  paths against it.

## 0.0.8 — 2026-12-18

- Enforce Tool.max_calls in the core loop: the effective per-tool cap is the
  tighter of Budget.per_tool and the tool contract max_calls, stopping with
  tool_calls_exceeded. max_calls must be at least 1.

## 0.0.7 — 2026-12-16

- Add MCP/Skills extensions: MCP client (stdio/HTTP) and approval-gated server,
  three-tier skill trust with hash pinning, and harness mounting via
  `extensions=` on all presets (example 09).
- Studio phase 2: structured parameter forms with JSON round-trip, template
  library, single-step/breakpoint debugging with a journal cursor carrying
  node inputs, auto-layout, minimap, and undo/redo.
- Examples run on a real LLM API when a key is configured
  (`LOOM_MODEL_API_KEY`/`OPENAI_API_KEY`, optional base URL/model) and fall
  back to deterministic ScriptedModel otherwise; `LOOM_REAL_MODEL=0/1`
  forces the mode. CI runs every numbered example zero-key.
- Replace the hand-written urllib OpenAI-compatible adapter with the official
  `openai` SDK (`AsyncOpenAI`); runtime dependencies are now pydantic, ddgs,
  and openai.
- Move sell outreach into `examples/sell_outreach_agent/` as a complete
  application (targeted-source product/KOL research report with a
  draft-then-confirm tail, fake backend by default).
- Add `AGENTS.md` project memory: new examples/features must sync CI, README,
  and the docs-site tutorials.

- Add governed `react_agent`, `plan_execute_agent`, `reflexion_agent`, and
  `debate_agent` harness presets with shared journal/approval/budget semantics.
- Resume paradigm-level approval pauses through the complete plan, reflection,
  and debate control loops, including repeated pauses and explicit terminal
  state cleanup.
- Thicken harness planning, confined workspace memory, deterministic history compaction, and subagent envelopes.
- `simple_agent` is now a minimal core stack; `deep_agent` retains the full middleware stack.
- `Agent.as_tool` now accepts optional parent-ledger delegation: child steps/tokens/cost are capped from parent remaining budget and reconciled once; write-capable child delegates require approval and return structured denial envelopes; child middleware is isolated. These are additive compatibility hooks.
- `research_agent.read_source` reads existing local files; non-file registrations return an explicit unavailable-content response rather than pretending the source identifier is content.
- `Agent.as_tool.allowlist` narrows child-visible tools without widening permissions; `max_depth/depth` reject recursive delegation beyond the configured bound; the envelope fields provide stable success, stopped, denied, and error shapes; each child gets a fresh middleware/context stack; the delegate schema requires `task`; and `parent_ledger` caps and reconciles child steps/tokens/cost. These additions preserve old calls when omitted, while enabling explicit parent budgeting and approval boundaries.
- `coding_agent(workspace=...)` now constrains the default local sandbox to that workspace; callers using a custom sandbox retain full control.
- Child delegation now resumes sequential approval pauses until a terminal result (bounded), reconciles child usage on every terminal path, and `UsageLedger.reconcile_child` validates steps/tokens/cost/wall-time projections atomically before mutating the parent ledger, reporting the actual exceeded dimension.
- Thicken the workflow engine with crash-safe checkpoint recovery, idempotent pending writes, explicit parallel joins and gate retry edges, auditable child-budget settlement, and journal replay/fork time travel. `budget_override` on resume is a tree-wide re-authorization ceiling propagated to subworkflow child envelopes; child allocations persist in the parent checkpoint and settle delta-only, so a budget-stopped child finishes on resume without re-running completed nodes or double-counting usage.

## 0.0.6 — 2026-12-15

- Merge the RSI governed self-improvement extension work into main: R1/R2 task suites, calibration runners, cross-process ledger, sandbox suite, and recorded experiment evidence.
- Make RSI experiment budgets opt-in hard gates; correct ledger accounting and add the Claude Code baseline comparison.
- Add the deterministic adversarial governance benchmark (`bench/adversarial_governance.py`) with recorded results.
- Move the documentation site out of this repository to loom-community/docs (https://loom-community.github.io/docs/); remove the in-repo MkDocs sources and docs workflow.
- Skip RSI sandbox tests on hosts without user namespaces.

## 0.0.5 — 2026-12-14

- Rebuild tool-call history with provider call ids in the OpenAI-compatible adapter: recorded assistant tool_calls are replayed with matching role=tool results, falling back to user-role tool results for unrecorded outputs.

## 0.0.4 — 2026-12-14

- Present tool outputs without call ids as user-role tool results so strict Chat Completions endpoints accept them.
- Add `OpenAICompatibleModel.from_env()` reading LOOM_MODEL_BASE_URL, LOOM_MODEL_API_KEY/OPENAI_API_KEY, and LOOM_MODEL.

## 0.0.3 — 2026-12-14

- Strip nonstandard fields from tool schemas sent to OpenAI-compatible endpoints (keep name, description, parameters only).
- Surface model endpoint HTTP errors with status code and response detail instead of opaque failures.

## 0.0.2 — 2026-12-14

- Rename the PyPI distribution to loom-runtime (loomai was rejected as too similar to an existing project); import name remains loom.
- Point project URLs and documentation at the loom-community organization.
- Ship py.typed so type checkers use the inline annotations.

## 0.0.1 — 2026-12-14

- Initial public package release of the LOOM core and Workflow APIs.
- Added executable Examples 1–3 covering agents, approvals, and deterministic workflows.
- Added MCP and Skills extensions, trust registry, sandbox, and coding-agent harness tools.
- Added benchmark pre-registration and initial engineering quality gates.
- Added contributor, conduct, security, and issue/PR guidance.
