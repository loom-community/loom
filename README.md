# LOOM

<p align="center"><img src="docs/design/loom-icon.png" width="120" alt="LOOM logo"></p>

[English](README.md) | [简体中文](README.zh-CN.md)

**LOOM — Loop Orchestration & Operations Management.**

**Governed agents you can replay, gate, and budget.**

LOOM is a minimal, extensible agent runtime that weaves agents into workflows.

Like a loom weaving weft through warp, LOOM weaves agent runs through deterministic workflow structure: a tiny core loop, composable orchestration, ready-made harness presets, MCP/Skills extensions, and a visual studio. Every run is **replayable, gated, and budgeted**.

## Why it exists

The hard part of production agents is not one model call, but everything around it: long-running execution that survives crashes, write operations that must not run unapproved, token budgets that must not silently blow up, and trajectories you can replay in CI when something goes wrong. Most frameworks optimize for demos; LOOM optimizes for those engineering guarantees, with a core small enough to read in an afternoon.

## Design principles

- **Replayable:** the journal records every nondeterministic event (model outputs, tool results, human decisions, clock, IDs); replay is byte-for-byte consistent and usable in CI and evals.
- **Gated:** code-enforced Policy returns Allow / Deny / RequireApproval. Approval shows validated arguments — what you approve is exactly what executes. Prompts are never the security boundary.
- **Budgeted:** hard limits on steps, tokens, cost, wall time, and per-tool calls, declared by the caller. Overruns terminate structurally and can resume; there is no hidden small cap in the kernel.
- **Minimal core, layered growth:** Core stays under 3,000 lines with small runtime dependencies (Pydantic, DDGS, and the official OpenAI SDK). Workflow orchestration, harness presets, MCP/Skills, and the visual Studio are layers on top, never inside the loop.
- **One IR, three entrances:** code Builder, visual canvas, and presets all produce the same WorkflowSpec; layout never affects the semantic hash, so workflows live in git and CI like code.

## Architecture

| Layer | Responsibility |
| --- | --- |
| `loom.core` | Async agent loop, typed Tool contract, event stream, Policy gate, Budget ledger, journal/checkpoint, deferred approval, replay/fork, narrow Model protocol. |
| `loom.workflow` | WorkflowSpec IR, static validation, deterministic Runner, node checkpointing, pause/resume, Builder API and code export. |
| `loom.workflow.governance` | Runtime-enforced self-modification boundary: `SpecBoundary`, `MutationPolicy`, `SealedEval`. Candidate specs are validated, budget-reserved, journaled, and promoted only by a named human. |
| `loom.harness` | Ready-made presets (`simple_agent`, `deep_agent`, `coding_agent`, `research_agent`) plus governed paradigms (`react_agent`, `plan_execute_agent`, `reflexion_agent`, `debate_agent`). |
| `loom.extensions` | MCP client/server, Skills (`SKILL.md`) loading, three-tier trust with hash pinning for external tools, and governed multi-agent teams. *(P1 complete)* |
| Studio | Visual editor/debugger for WorkflowSpec: import existing Python agent code via AST, drag-and-drop orchestration, export a runnable Python script. *(complete)* |

## Quick start

Requires Python 3.11 or newer. Install the published PyPI package with pip:

```bash
pip install loom-runtime
```

For development from source:

```bash
git clone https://github.com/loom-community/loom.git
cd loom
uv sync --extra dev
uv run python examples/01_hello_agent.py   # zero-key, deterministic ScriptedModel
uv run --extra dev pytest -x -q
```

### Example model environment

Examples use `LOOM_MODEL_API_KEY` (or `OPENAI_API_KEY`) for an OpenAI-compatible model. If `LOOM_REAL_MODEL` is unset or empty, a non-blank key automatically selects real mode; no key selects deterministic `ScriptedModel`. `LOOM_REAL_MODEL=0` forces scripted mode, while `=1` requires a key; any other value is an error. `LOOM_MODEL_API_KEY` takes precedence. Optional `LOOM_MODEL_BASE_URL` and `LOOM_MODEL` select the endpoint and model. Startup mode lines show only model name and host, never credentials.

| Variable | Required | Default | Example |
| --- | --- | --- | --- |
| `LOOM_MODEL_API_KEY` | Real mode | unset | `LOOM_MODEL_API_KEY=sk-...` |
| `OPENAI_API_KEY` | Fallback key | unset | `OPENAI_API_KEY=sk-...` |
| `LOOM_REAL_MODEL` | No | auto by key | `LOOM_REAL_MODEL=0` |
| `LOOM_MODEL_BASE_URL` | No | `https://api.openai.com/v1` | `LOOM_MODEL_BASE_URL=https://api.example/v1` |
| `LOOM_MODEL` | No | `gpt-4o-mini` | `LOOM_MODEL=my-model` |

```bash
LOOM_MODEL_API_KEY=sk-... uv run python examples/01_hello_agent.py
```

Examples 05 and 06 do not use an LLM; example 06 forces scripted mode in subprocess demonstrations.

The smallest agent:

```python
from loom import Budget, ScriptedModel, simple_agent, tool

@tool(side_effect="read")
async def search(query: str) -> list[str]:
    """Return a small set of search results."""
    return [f"result for {query}"]

agent = simple_agent(model=ScriptedModel([...]), tools=[search],
                     budget=Budget(tokens=20_000, steps=10))
result = await agent.run("查一下 LOOM 框架的设计要点")
```

### Running Studio

Studio is the visual entrance to the same WorkflowSpec. Start the local API from the
repository root, then the web canvas:

```bash
uv run --extra studio uvicorn loom.studio.server.app:app --port 8765
cd studio/web && npm install && npm run dev   # http://localhost:5173
```

`examples/06_studio_roundtrip.py` exercises import, edit, export, and independent execution
without a model key.

### Agent paradigm presets

All presets use the same journal, policy gate, and usage ledger as the core
loop. Choose the smallest semantics that make the run auditable:

Approval pauses are resumable at the paradigm boundary: call `resume()` with
the returned pause token to continue the complete plan, reflection, or debate
control loop. A second approval pause returns another token; terminal results
clear continuation state and a later or mismatched resume raises an explicit
error. Rejections remain auditable and finish with an explicit stop reason.

| Preset | Use it when | Compared with `simple_agent` | Cost |
| --- | --- | --- | --- |
| `simple_agent` | A direct model/tool loop is enough | Implicit loop and minimal middleware | Lowest |
| `react_agent` | You need explicit thought/action/observation audit trails | Adds an explicit trajectory and hard `max_steps` | More journal events |
| `plan_execute_agent` | Work benefits from an approved multi-step plan | Adds plan versions, step status, approval, and bounded replanning | Planning turn/state |
| `reflexion_agent` | Results need evaluator-driven retries | Adds evaluation and reflection context between attempts | Extra attempts and budget |
| `debate_agent` | A decision benefits from multiple viewpoints | Adds bounded viewpoint rounds and a journaled host verdict | Multiple model turns |

Use `simple_agent` for short, low-risk tasks; choose a paradigm when its
additional audit or convergence contract is worth the extra turns and ledger
usage. See `examples/10_agent_paradigms.py` for a zero-key deterministic run.

The fourth preset is `debate_agent` rather than `tree_search_agent`: debate
reuses the existing governed loop with clear round and verdict boundaries and
is straightforward to test deterministically. Tree search would require new
branch-state isolation, scoring, and backtracking semantics that do not fit
the current loop state model. This rationale should also be synchronized to
the external `loom-community/docs` harness documentation.

Examples are executable specifications, written before the framework they exercise:

- `examples/01_hello_agent.py` — minimal core, tool contract, budget termination.
- `examples/02_approval_agent.py` — deterministic write-tool approval: pause, approve, resume; reject and replan.
- `examples/03_research_workflow.py` — Builder orchestration with parallel join, gate retry, human approval; JSON spec hashes identically.
- `examples/04_deep_agent_task.py` — completed P1 deep-agent harness preset with deterministic planning and filesystem memory.
- `examples/05_mcp_and_skills.py` — completed P1 MCP/Skills discovery, trust, and sandbox example.
- `examples/06_studio_roundtrip.py` — completed Studio import, edit, export, and independent execution round trip.
- `examples/07_sell_outreach.py` — thin entry for the sell outreach agent (targeted source discovery and draft preparation).
- `examples/08_deep_agent_middleware.py` — offline evidence for the deep-agent middleware stack (planning, filesystem memory, summarization, subagents).
- `examples/09_harness_extensions.py` — zero-key harness mounting of MCP and Skills extensions with approval and journal evidence.
- `examples/10_agent_paradigms.py` — deterministic runs of the ReAct, plan-execute, reflexion, and debate paradigms.
- `examples/11_multiagent_team.py` — zero-key multi-agent teams: supervisor delegation, peer handoff, sequential pipeline, and parallel fan-in with a shared budget and journal.
- `examples/deep_research_agent/` — completed deep-research demo with a local knowledge fixture.
- `examples/medical_assistant/` — completed medical-assistant demo using a local knowledge base and safety boundaries.
- `examples/sell_outreach_agent/` — targeted source discovery and KOL/product intelligence with compliance-gated draft preparation; zero-key fixture mode, optional ddgs search, official API adapter protocol.

### Enabling MCP and Skills in harnesses

Extensions are mounted additively through the `extensions=` parameter; existing `tools=` calls remain valid. Convert discovered MCP tools or loaded Skills with `extension_to_tool` when you need one tool, or pass the extension objects directly:

```python
from loom import ScriptedModel, simple_agent
from loom.extensions import extension_to_tool

agent = simple_agent(model=ScriptedModel([...]), extensions=[extension])
```

External extensions are treated as untrusted and approval-gated. MCP description hashes and Skill content/script pins are checked before execution; a changed pin requires fresh approval. Skills disclose their body only when called, and scripts continue through the configured sandbox.

### Multi-agent teams (extension)

`loom.extensions.multiagent` adds four governed team shapes over the same
core loop, without changing core: `supervisor_team` (orchestrator-workers via
`delegate_<worker>` tools), `handoff_team` (swarm-style peer routing via
`transfer_to_<peer>`), `pipeline_team` (sequential stages), and `parallel_team`
(concurrent fan-out with a reducer or judge agent). Every team shares one
hard-budget ledger (worker usage reconciled exactly once) and one append-only
journal. Workers are read-only by default; only `supervisor_team(read_only=False)`
reaches write tools, gated by the normal approval pause/resume contract.

```python
from loom import Budget, ScriptedModel
from loom.extensions.multiagent import AgentSpec, supervisor_team

researcher = AgentSpec(name="researcher", model=ScriptedModel(["findings"]))
lead = AgentSpec(name="lead", model=ScriptedModel([
    {"tool_call": {"name": "delegate_researcher", "arguments": {"task": "look up X"}}},
    "synthesis",
]))
team = supervisor_team(supervisor=lead, workers=[researcher], budget=Budget(steps=12))
result = await team.run("answer X")
```

### Self-modification boundary

`loom.workflow.governance` is the mechanism that keeps self-improvement governed. A candidate
`WorkflowSpec` must pass `SpecBoundary`: static validation, rejection of immutable-field edits,
budget reservation before any call, a journaled submission, and promotion by a named human
approver. `SealedEval` keeps evaluation tasks sealed from the candidate. The host supplies the
immutable fields, allow-lists, and bounds through `MutationPolicy`; the agent cannot change or
bypass them.

Evolution algorithms are deliberately outside the runtime. They live in
[`loom-evolve`](https://github.com/loom-community/loom-evolve) and can only submit candidates
through this boundary. Nothing auto-promotes or auto-deploys.

## Documentation

The bilingual documentation is published at [LOOM documentation](https://loom-community.github.io/docs/). Start with the [English quickstart](https://loom-community.github.io/docs/quickstart/) or [中文快速开始](https://loom-community.github.io/docs/zh/quickstart/).

Current release: `loom-runtime` 0.0.13 on PyPI. Benchmark reports are [external harness results](bench/EXTERNAL-RESULTS.md), [adversarial governance results](bench/ADVERSARIAL-RESULTS.md), and [middleware ablation results](bench/ABLATION-RESULTS.md); the pre-registered methodology is in [bench/PREREGISTRATION.md](bench/PREREGISTRATION.md).

## Ecosystem

- [`loom-runtime`](https://pypi.org/project/loom-runtime/) — the minimal extensible runtime. Install with `pip install loom-runtime` and import it as `loom`.
- [`loom-code`](https://github.com/loom-community/loom-code) — a governed Rust coding agent. The v0.1.1 GitHub Release ships macOS (dmg), Windows (NSIS), and Linux (deb/tar.gz) install packages plus bare binaries with SHA256SUMS (unsigned, not notarized).
- [`loom-agent`](https://github.com/loom-community/loom-agent) — a multi-endpoint personal agent with a LOOM governance kernel, currently in development.
- [`loom-evolve`](https://github.com/loom-community/loom-evolve) — the governed scaffold evolution engine (RSI experiments), kept outside the runtime; experimental, with negative results preserved.
- [`loomia`](https://github.com/loom-community/loomia) and [`loomia-train`](https://github.com/loom-community/loomia-train) — the hand-written tiny-LLM teaching pair: model core and training companion.
- [`docs`](https://loom-community.github.io/docs/) — the bilingual tutorial site for the ecosystem.

Design documents (Chinese) live in [`docs/design/`](docs/design/): PRD, complete design, WorkflowSpec IR, benchmark plan, and development plan.

## Status and roadmap

- **P0 Core + Workflow** — complete: Examples 1–3, crash recovery, and 100-run replay checks are green.
- **P1 Harness + Extensions** — complete: presets, MCP/Skills, three-tier trust, deep-research and medical demos, and human-confirmed outreach validation.
- **Studio** — complete: AST import, canvas orchestration, script export, and round-trip example.
- **Governance boundary** — complete: `loom.workflow.governance` enforces the self-modification boundary at runtime; the RSI engine is extracted to `loom-evolve`.
- **P3 Release** — `loom-runtime` 0.0.13 on PyPI (`import loom`), benchmark comparison against mainstream harnesses with pre-registered methodology.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md), run the test suite, and keep the core small: new capability belongs in a layer above the loop unless an Example proves it must be inside.

## Influences and references

LOOM was designed from scratch after studying how excellent open-source agent
projects solve the same problems. It borrows ideas, not code; the debts worth
naming:

- [pi](https://github.com/badlogic/pi-mono) — the skeleton teacher: a tiny
  agent core, extension-first design, append-only trajectory logs, and
  steering/follow-up queues. LOOM keeps the core small for the same reason:
  a reader should be able to read it, then write their own harness.
- [deepagents](https://github.com/langchain-ai/deepagents) — the capability
  checklist teacher: planning, filesystem memory, subagents, and context
  summarization/offloading as harness middleware. LOOM implements the same
  checklist as governed middleware instead of an assembler over a larger
  framework.
- [LangGraph](https://github.com/langchain-ai/langgraph) — checkpointing and
  time-travel for workflow state; LOOM pushes further on idempotent recovery
  (a write intent without an outcome never silently re-runs).
- [Dify](https://github.com/langgenius/dify) — visual drag-and-drop workflow
  building; LOOM Studio edits the same WorkflowSpec the code Builder produces,
  so the canvas is an entrance, not a second runtime.
- [smolagents](https://github.com/huggingface/smolagents) and the
  [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) —
  proof that a small surface can stay capable; both appear in our
  [external harness benchmark](bench/EXTERNAL-RESULTS.md).
- Protocols over reinvention: [MCP](https://modelcontextprotocol.io/) for
  tools, Agent Skills (`SKILL.md`) for packaged know-how, and the official
  OpenAI SDK for the model adapter.

Where LOOM differs is the governance layer those projects leave to the
application: replayable journals, code-enforced approval gates, and hard
budgets as kernel semantics rather than add-ons.

## License

Apache-2.0 © Maxime SHE. See [LICENSE](LICENSE).
