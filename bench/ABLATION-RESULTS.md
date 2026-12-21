# LOOM middleware ablation results

Run date: 2026-12-21  
Script: [`middleware_ablation.py`](middleware_ablation.py). Raw rows: [`ablation-results.json`](ablation-results.json) (36 rows; now the round-5 subset rerun — round-4 36 rows are in git history at `86740c2`, round-3 24 rows at `efefcc6`, second-round 72 rows at `253a4c4`, first-round rows at `8fd4a18`, earlier tables below are retained).  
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

## Round 3 subset rerun (2026-12-21 late, after `bca5ae2`)

Change since the post-fix rerun: `bca5ae2` — the sandbox default cwd is now
the allowed workspace and a relative `write_file` path resolves inside that
workspace instead of the process cwd; `read_offloaded_history` on an unknown
key returns a structured `unknown_offloaded_history_key` error listing the
available keys instead of raising. Subset only: `summarization` and `coding`
x 4 tasks x 3 reps (24 rows), same setup otherwise. The other four configs
were not rerun in this round.

**Verdict: `coding` T3 turned green (3/3); `summarization` T2 did not (0/3).**

Three-round comparison of the two target cells:

| Cell | Round 1 (`8fd4a18`) | Round 2 post-fix (`253a4c4`) | Round 3 subset (after `bca5ae2`) |
|---|---|---|---|
| `coding` T3_coding | 0/3, ended in `DeferredToolRequests`, tokens unrecorded, avg wall 61s | 0/3, `steps_exceeded` 3/3, avg 19,972 tokens, avg wall 106s | **3/3, avg 13,622 tokens, avg wall 67s** |
| `summarization` T2_longdoc | 0/3, avg 3,905 tokens, avg wall 41s, answered with a bare greeting | 0/3, `tool_failed` 3/3 (core artifact UUID passed as history key), avg 9,369 tokens, avg wall 61s | **0/3, `steps_exceeded` 3/3, avg 15,068 tokens, avg wall 82s** |

Reading of the two cells:

- **coding T3 is fixed on the file check, not yet clean on termination.**
  `calc.py` read back correct in all 3 reps, so the workspace-relative
  sandbox paths were the missing piece. But only rep 0 ended cleanly
  (`done`); rep 1 is `ok` with stop `tool_failed` (a `run_command` shell
  string treated as an executable name) and rep 2 is `ok` with stop
  `steps_exceeded`. The preset now does the coding task; it does not yet
  reliably stop once the task is done.
- **summarization T2 still has no working read path to the needle facts.**
  The structured unknown-key error removed the `tool_failed` ending, but all
  3 reps then burned the full 40-step budget (`steps_exceeded`) without
  answering, and the round-1 token advantage is gone in this round
  (15,068 avg tokens vs 3,905 in round 1). Listing available history keys
  does not give the model the core artifact content behind the offloaded
  `read_doc` result; finding 4's missing core artifact read path remains
  the blocker, and T2 still cannot validate summarization.

Everything else in the subset held: both configs still 3/3 on T1
(summarization avg 637 tokens / 10s, coding avg 836 tokens / 10s),
summarization still 0/3 on T3/T4, coding still 0/3 on T2 (avg 22,014
tokens / 113s) and T4. Subset totals: summarization 3/12, coding 6/12
(up from 3/12 in rounds 1-2, entirely from T3).

Three-round conclusion: filesystem remains the only layer with a clean,
decisive win (T4 0/3 → 3/3, rounds 1-2; not rerun in round 3); planning
showed no measurable benefit in rounds 1-2; the coding preset is now proven
on this one coding task after the sandbox-path fix, with loop termination
as the remaining defect; summarization's long-document value is still
unproven because T2 remains blocked on the core artifact read path, not on
compaction itself.


## Round 4 subset rerun (2026-12-22, after `0f6dbf7`)

Change since round 3: `0f6dbf7` — the core loop now registers a builtin
`read_artifact` paging tool (`artifact_id`, `offset`, `limit=4000`) for
offloaded tool results, directly addressing finding 4's missing core
artifact read path. Subset only: `simple`, `summarization` and `deep`
x 4 tasks x 3 reps (36 rows), same setup otherwise. `planning`,
`filesystem` and `coding` were not rerun in this round.

**Verdict: T2 did not turn green for any config.** All three configs
scored 0/3 on `T2_longdoc`, and all 9 T2 rows ended `steps_exceeded` —
the same end state as round 3's summarization rows. Exposing the artifact
read tool was not sufficient; whether the model pages through the artifact
without converging, re-reads chunks, or never synthesizes the three needle
facts needs a trace-level look, which the summary rows alone cannot settle.

Four-round comparison of T2 (the target cell of rounds 2-4):

| Config | Round 1 (`8fd4a18`) | Round 2 post-fix (`253a4c4`) | Round 3 subset (after `bca5ae2`) | Round 4 subset (after `0f6dbf7`) |
|---|---|---|---|---|
| `simple` T2_longdoc | 0/3, avg 15,112 tokens, avg wall 79s | 0/3, avg 10,898 tokens, avg wall 67s | not rerun | **0/3, `steps_exceeded` 3/3, avg 16,879 tokens, avg wall 81s** |
| `summarization` T2_longdoc | 0/3, avg 3,905 tokens, avg wall 41s, answered with a bare greeting | 0/3, `tool_failed` 3/3 (core artifact UUID passed as history key), avg 9,369 tokens, avg wall 61s | 0/3, `steps_exceeded` 3/3, avg 15,068 tokens, avg wall 82s | **0/3, `steps_exceeded` 3/3, avg 13,411 tokens, avg wall 82s** |
| `deep` T2_longdoc | 0/3, avg 10,994 tokens, avg wall 67s | 0/3, avg 13,967 tokens, avg wall 71s | not rerun | **0/3, `steps_exceeded` 3/3, avg 17,207 tokens, avg wall 87s** |

Everything else in the subset held its earlier pattern: T1 3/3 for all
three configs (simple avg 672 tokens / 8s, summarization 731 / 11s, deep
928 / 9s — simple still cheapest); T3 0/3 for all three (none of these
configs exposes workspace file tools, so this is by design); T4 only
`deep` 3/3 (avg wall 52s), simple and summarization 0/3. Subset totals:
simple 3/12, summarization 3/12, deep 6/12 — identical to rounds 1-2.
Summarization used ~21% fewer T2 tokens than simple this round (13,411 vs
16,879) at the same wall time, but with success still 0/3 that is a cost
difference on a failing task, not evidence the layer works.

## Round 5 subset rerun (2026-12-22, after `d1f18da`)

Change since round 4: `d1f18da` — `read_artifact` now caps each chunk at
3,500 chars (under the 4,096-char offload threshold, so a chunk is no longer
itself offloaded back into artifact metadata) and returns plain text with an
offset header instead of a dict; the bench T2 check also became
comma-normalized (`92,000` now counts, where rounds 1-4 required `92000` —
noted for honesty, though rounds 1-4 T2 rows mostly ended `steps_exceeded`
with no answer to check). Subset only: `simple`, `summarization` and `deep`
x 4 tasks x 3 reps (36 rows), same setup otherwise. `planning`,
`filesystem` and `coding` were not rerun in this round.

**Verdict: T2 partially turned green — `simple` 2/3 and `deep` 2/3, but
`summarization` still 0/3.** This is the first round in which any config
answered T2 correctly, so the core artifact read path (finding 4) is now
demonstrably usable end to end; the remaining T2 failure is specific to the
summarization config rather than shared by every config.

Five-round comparison of T2 (the target cell of rounds 2-5):

| Config | Round 1 (`8fd4a18`) | Round 2 post-fix (`253a4c4`) | Round 3 subset (after `bca5ae2`) | Round 4 subset (after `0f6dbf7`) | Round 5 subset (after `d1f18da`) |
|---|---|---|---|---|---|
| `simple` T2_longdoc | 0/3, avg 15,112 tokens, avg wall 79s | 0/3, avg 10,898 tokens, avg wall 67s | not rerun | 0/3, `steps_exceeded` 3/3, avg 16,879 tokens, avg wall 81s | **2/3, avg 18,234 tokens, avg wall 52s** (fail rep answered "not found", no `steps_exceeded`) |
| `summarization` T2_longdoc | 0/3, avg 3,905 tokens, avg wall 41s, answered with a bare greeting | 0/3, `tool_failed` 3/3 (core artifact UUID passed as history key), avg 9,369 tokens, avg wall 61s | 0/3, `steps_exceeded` 3/3, avg 15,068 tokens, avg wall 82s | 0/3, `steps_exceeded` 3/3, avg 13,411 tokens, avg wall 82s | **0/3, avg 16,624 tokens, avg wall 59s** (2 reps answered "not stated/specified", 1 `steps_exceeded`) |
| `deep` T2_longdoc | 0/3, avg 10,994 tokens, avg wall 67s | 0/3, avg 13,967 tokens, avg wall 71s | not rerun | 0/3, `steps_exceeded` 3/3, avg 17,207 tokens, avg wall 87s | **2/3, avg 16,409 tokens, avg wall 57s** (fail rep `steps_exceeded` at 30,131 tokens; passing reps 9,221 / 9,877 tokens) |

Reading of the round:

- **The chunk-under-threshold fix is what unblocked T2.** Rounds 1-4 were
  0/3 for every config (round 4: 9/9 `steps_exceeded` even with
  `read_artifact` exposed, because a 4,000-char chunk plus dict metadata
  crossed the offload threshold and came back as artifact metadata again).
  Capping chunks at 3,500 chars of plain text let `simple` and `deep`
  actually page the document and answer all three needle facts in 2 of 3
  reps each, with wall time down to ~52-57s from ~81-87s in round 4.
- **`summarization` is now the only T2 failure, and it fails differently.**
  Two reps answered that the facts were "not stated/specified" instead of
  paging to them, and one burned the step budget. Its round-1 cost advantage
  is also gone: avg 16,624 tokens is in line with `deep` (16,409) and only
  ~9% under `simple` (18,234), at 0/3 success. Whatever compaction does to
  the artifact id / paging state, in this setup it prevents the read path
  that now works without it — `deep` contains summarization too but still
  passed 2/3, so the interaction needs a trace-level look rather than a
  blanket claim.
- Everything else in the subset held its earlier pattern: T1 3/3 for all
  three configs (simple avg 672 tokens / 9s, summarization 730 / 10s, deep
  916 / 8s — simple still cheapest); T3 0/3 for all three (by design, no
  workspace file tools in these configs); T4 only `deep` 3/3 (avg wall
  51s), simple and summarization 0/3. Subset totals: simple 5/12 (up from
  3/12, entirely from T2), summarization 3/12 (unchanged), deep 8/12 (up
  from 6/12, entirely from T2).

## Final ablation conclusion (five rounds)

- **Filesystem is the only layer with a clean, decisive win**: T4 memory
  0/3 -> 3/3 whenever `FilesystemMiddleware` is present (rounds 1-2
  filesystem and deep; rounds 4-5 deep again 3/3), and nothing else moves T4.
- **The coding preset is proven on this one coding task** after the
  sandbox-path fix (round 3: `coding` T3 3/3), with loop termination after
  task completion as the remaining defect; it was not rerun in rounds 4-5.
- **Planning showed no measurable benefit** in rounds 1-2 and only added
  tokens; these tasks are not long-horizon enough to judge it in general.
- **The core artifact read path is fixed; summarization's long-document
  value remains unproven — now against a working baseline.** T2 was 0/3 for
  every config in rounds 1-4, through three successive fixes (instruction
  protection + history read tool, structured unknown-key error, builtin
  `read_artifact` paging); round 5's chunk-under-offload-threshold fix
  turned `simple` and `deep` to 2/3, closing finding 4. `summarization`
  alone stayed 0/3 in all five rounds and lost its round-1 token advantage,
  so on this task the layer currently subtracts capability rather than
  cost. Next step is trace-level diagnosis of a summarization T2 run (why
  the artifact id / paging state does not survive compaction, and why
  `deep`, which also includes summarization, still passes) before any
  claim that the layer helps long documents.
- **T1 needs no middleware** in every round; simple is consistently the
  cheapest passing config.

## Caveats

- n=3 per cell, one model, one task per class — directional, not statistical.
- T4 token usage and per-run step counts were not recorded (`null` in raw rows).
- Wall times include provider latency and are noisy at this sample size.
