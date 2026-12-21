# LOOM middleware ablation results

Run date: 2026-12-21  
Script: [`middleware_ablation.py`](middleware_ablation.py). Raw rows: [`ablation-results.json`](ablation-results.json) (72 rows; now the post-fix rerun — first-round rows are in git history at `8fd4a18`, first-round tables below are retained).  
Setup: real model via `OpenAICompatibleModel.from_env()`, same loop/tools/budget for every config
(`Budget(steps=40, tokens=120_000, wall_s=240)`), 3 reps per cell, deterministic success checks.

## Configs

| Config | Stack |
|---|---|
| `simple` | `simple_agent`, no middleware |
| `planning` | simple + `PlanningMiddleware` |
| `filesystem` | simple + `FilesystemMiddleware(workspace)` (exposes `read_memory`/`write_memory` only) |
| `summarization` | simple + `SummarizationMiddleware(max_messages=8, max_chars=6000)` |
| `deep` | `deep_agent`: Planning + Filesystem + Summarization + Usage + Subagents |
| `coding` | `coding_agent`: Planning default + approval-gated sandbox `run_command`/`write_file` tools |

## Tasks

- **T1_multistep** — chain 6 `get_price` calls, sum, add 10% tax, answer `126.5`.
- **T2_longdoc** — `read_doc("report")` returns a long document with 3 needle facts; answer all three.
- **T3_coding** — fix `calc.py` in the workspace (`a-b` → `a+b`); check reads the file back.
- **T4_memory** — phase 1 store codename/deadline, phase 2 fresh agent, same workspace, recall both.

## Success (ok / 3)

| Config | T1_multistep | T2_longdoc | T3_coding | T4_memory | Total |
|---|---:|---:|---:|---:|---:|
| simple | 3/3 | 0/3 | 0/3 | 0/3 | 3/12 |
| planning | 3/3 | 0/3 | 0/3 | 0/3 | 3/12 |
| filesystem | 3/3 | 0/3 | 0/3 | **3/3** | **6/12** |
| summarization | 3/3 | 0/3 | 0/3 | 0/3 | 3/12 |
| deep | 3/3 | 0/3 | 0/3 | **3/3** | **6/12** |
| coding | 3/3 | 0/3 | 0/3 | 0/3 | 3/12 |

## Avg tokens per run

| Config | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| simple | 582 | 15,112 | 217 | not recorded |
| planning | 733 | 17,958 | 314 | not recorded |
| filesystem | 652 | 15,959 | 276 | not recorded |
| summarization | 586 | **3,905** | 249 | not recorded |
| deep | 800 | 10,994 | 358 | not recorded |
| coding | 840 | 18,406 | not recorded (ended deferred) | not recorded |

## Avg wall seconds per run

| Config | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| simple | 13 | 79 | 5 | 9 |
| planning | 16 | 87 | 6 | 9 |
| filesystem | 9 | 83 | 5 | 42 |
| summarization | 15 | **41** | 6 | 9 |
| deep | 9 | 67 | 6 | 50 |
| coding | 9 | 86 | 61 | 9 |

## Findings

1. **Filesystem is the only layer with a clean, decisive effect.** Cross-session memory (T4)
   goes 0/3 → 3/3 when `FilesystemMiddleware` is present, and `deep` inherits exactly that win.
   Removing it from `deep` is the one ablation in this suite that clearly breaks a task class.
   Cost: T4 wall 42–50s vs 9s fail-fast without it (two agent phases plus memory write/read).

2. **Planning showed no measurable benefit here.** It never changed a success outcome and added
   ~26% tokens on T1 (733 vs 582). That is evidence about these four tasks, not about planning
   in general — none of them is long-horizon enough to need a plan.

3. **Summarization cuts cost, not failure.** On T2 it used ~74% fewer tokens than simple
   (3,905 vs 15,112) and about half the wall time (41s vs 79s), and `deep` (which includes it)
   was likewise cheaper than simple/planning/coding. But success stayed 0/3 and the
   summarization config answered with a bare greeting — compaction dropped the needle and
   effectively the task. Cheap and wrong is not a pass.

4. **T2 is currently invalid as a middleware test — it measures a core gap, not middleware.**
   Every config scored 0/3. The core loop offloads tool results over 4,096 chars to an artifact
   (`RunContext.offload` returns `{artifact_id, size, untrusted}`), but no `read_artifact` tool is
   exposed to the model, so the needle facts are unreachable no matter which middleware is
   stacked. Several runs say exactly that ("read_doc returned only artifact metadata"); 9 of 72
   rows ended `steps_exceeded`, mostly on T2. Fix the artifact read path first, then rerun T2
   before drawing any summarization conclusion.

5. **T3: no config fixed the file, including `coding`.** simple/planning/summarization have no
   file tools; filesystem/deep only expose memory tools, so their "can't edit workspace files"
   is by design. `coding` was the only config to actually invoke approval-gated sandbox tools,
   but after up to 10 auto-approved resumes it still ended in `DeferredToolRequests`
   (avg 61s, tokens unrecorded) and `calc.py` was never fixed. The approval/completion path,
   not the model's intent, is the blocker to investigate.

6. **T1 needs no middleware.** All configs pass 3/3; simple is cheapest (582 tokens).
   Overhead ranking on T1: summarization ≈ simple < filesystem < planning < deep < coding.

## simple → coding: minimal change, honest verdict

In code, the minimal change is one constructor swap with identical model/tools/budget:

```python
# simple_agent(model=MODEL, tools=tools, budget=BUDGET)
coding_agent(model=MODEL, tools=tools, budget=BUDGET, workspace=workspace)
```

That adds the Planning default plus approval-gated `run_command`/`write_file` sandbox tools.
**This run does not prove that swap sufficient**: coding still scored 0/3 on the coding task
(finding 5), and it drops the filesystem layer, so T4 memory regresses vs `deep` (0/3 vs 3/3).
If a coding agent also needs durable memory, add it explicitly:
`coding_agent(..., middleware=[FilesystemMiddleware(workspace)])`.
Next step before claiming the preset works: fix the deferred-approval completion path and
rerun T3 alone; rerun T2 after exposing an artifact read tool.

## Post-fix rerun (2026-12-21, after fixes)

Changes since the first run: `4ef33f3` (approved tool payload is not re-deferred;
summarization protects the first user instruction), `f17e2f0`
(`read_offloaded_history` tool for summarization offload), and the bench
auto-approve loop raised from `range(10)` to `range(30)`. Same setup otherwise:
6 configs x 4 tasks x 3 reps, real model, same budget.

**Verdict: neither target cell turned green, and no success cell changed at all.**
The success matrix is identical to the first run (T1 3/3 everywhere;
filesystem/deep T4 3/3; everything else 0/3; totals 3/12, 3/12, 6/12, 3/12,
6/12, 3/12). The fixes changed the failure modes, not the outcomes:

| Cell | First run | Post-fix rerun |
|---|---|---|
| `coding` T3_coding | 0/3, ended in `DeferredToolRequests` after up to 10 auto-approved resumes, tokens unrecorded, avg wall 61s | **0/3, `steps_exceeded` 3/3**, avg 19,972 tokens, avg wall 106s |
| `summarization` T2_longdoc | 0/3, avg 3,905 tokens, avg wall 41s, answered with a bare greeting (needle compacted away) | **0/3, `tool_failed` 3/3** (`read_offloaded_history: '<uuid>'`), avg 9,369 tokens, avg wall 61s |

Reading of the two failure-mode changes:

- **coding T3** no longer stalls in the deferred-approval end state; it now
  runs until the 40-step budget is exhausted without fixing `calc.py`. The
  blocker moved from the approval/completion path to whatever the loop spends
  its steps on — that needs a trace-level look before claiming the preset works.
- **summarization T2** now reaches for `read_offloaded_history`, but every call
  fails with a bare UUID: the model passes the core artifact id from the
  offloaded `read_doc` result, which is not a summarization history key, so the
  store lookup misses. The core artifact read path (finding 4) is still the
  missing piece; the new tool only retrieves compacted history.

Everything else held: all configs still 0/3 on T2 (9 `steps_exceeded` rows on
T2, plus the 3 summarization `tool_failed` rows), filesystem/deep still the
only T4 winners (3/3, avg wall 54s / 106s), and T1 still needs no middleware
(simple cheapest at 586 avg tokens).

## Caveats

- n=3 per cell, one model, one task per class — directional, not statistical.
- T4 token usage and per-run step counts were not recorded (`null` in raw rows).
- Wall times include provider latency and are noisy at this sample size.
