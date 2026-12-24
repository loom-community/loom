# Ablation v3 formal-run protocol deviations

Each lane owns its chapter; do not edit another lane's chapter.

## Memory (Lane A: LongMemEval-S + LoCoMo)

Baseline: EXPERIMENT-PLAN-v3 §2–§3, Stage 0 adapter README
(`bench/adapters/memory/README.md`), preregistered question lists
(seed=20261222, unchanged: LongMemEval-S 60 = 6 types × 10;
LoCoMo 200 = cat1–4 × 50). Model gpt-5.6-sol (sub2api) for agent,
judge, and (below) LLM summarizer. Concurrency 1, disk-free floor
1.5GB checked before every config block. Token budget: originally a
45M lane cap; **cancelled by the user on 2026-12-22 before the formal
run proper** (quota sufficient) — full token accounting is retained
(agent/judge/summarizer split, ledger per checkpoint) because cost
efficiency is an experimental metric, but no token-based stop applies.
Usage materially above the Stage 0 extrapolation is flagged in
checkpoint/final reports, not blocking.

### 1. Summarization must actually fire (multi-message seeding)

Single-prompt stuffing can never trigger compaction (the stuffed prompt
is the protected first user message and inside the tail; Stage 0 smoke
evidence). Formal protocol therefore seeds history turn-by-turn into
`agent.loop.messages` (per session, native roles; LoCoMo speakers mapped
user/assistant with `Speaker:` prefixes kept), then `run(question)`.
Defaults unchanged: `max_messages=20, tail_messages=6`. Every row records
`seeded_messages` and `compaction_events` (journal `history_compacted`
count); a summarization/deep row with `seeded_messages > 20` and zero
compaction is classified failure class F, not silently accepted.
Compaction trigger rate is reported per benchmark × config.

### 2. Filesystem 64K cap: adapter-level virtual FS (no framework change)

`DiskFileSystem` caps a single write/read at 64,000 bytes and the
middleware only ever surfaces `.loom/memory.md` (injection +
`read_memory`); there is no list/read-arbitrary-file tool, so sharding
history across disk files would make it unreachable — sharding is
therefore **not** claimed. Formal runs use `FilesystemMiddleware()`
with `VirtualFileSystem`, which is exactly `deep_agent()`'s default
when no `workspace=` is given (no byte cap). Deviation vs a disk
workspace: (a) no 64K cap, so ingestion succeeds where
`deep_agent(workspace=...)` would raise/truncate on LongMemEval
histories (~460–500K chars); (b) no on-disk persistence across
processes — within a question the semantics (whole `.loom/memory.md`
injected as `[loom:memory]` system message on every model call,
`read_memory`/`write_memory` tools present, write approval-gated) are
identical. No framework code was changed for this lane; loom version
is the worktree HEAD (0.0.10 lineage). The filesystem config thus
measures memory-injection semantics, not disk persistence, and its
token cost is expected ≈ full-history (history re-sent every step).

### 3. Summarization-LLM config (added; conditional 6-vs-7 rule)

Plan §2 requires the shipped-default summarizer (sha256 placeholder,
non-semantic) and an LLM summarizer to be reported separately; the
Stage 0 adapter only had the default. Formal runner adds
`summarization-llm`: `SummarizationMiddleware(summarizer=<async LLM
callable>)`, same defaults (max_messages=20, tail=6), same seeding,
summarizer = gpt-5.6-sol with a fixed fact-preserving prompt
(names/dates/numbers/preferences/updates, old+new values), summarizer
tokens recorded per row (`summarizer_tokens_in/out`) and included in
`total_tokens` accounting. Relation to `deep`: `deep_agent()` defaults embed
the **default hash** summarizer plus planning + filesystem (empty
memory) + usage + subagents; `summarization-llm` is the standalone
semantic-summary arm, `summarization` the standalone shipped-default
arm. Neither is a subset of the other.

Config count: **7 configs** (60x7 + 200x7 = 1,820 rows):
no-memory / full-history / raw-retrieval / filesystem /
summarization (shipped default) / summarization-llm / deep.
A conditional 6-vs-7 rule was pre-registered when a 45M lane cap
applied (drop standalone `summarization`, whose mechanism remains
inside `deep`, if probe projection exceeded the cap); the user's
2026-12-22 cancellation of token limits (above) mooted the condition
before the formal run proper, so both summarizer variants run
standalone and `deep` keeps its embedded default. The question lists
never change. Probe rows (first preregistered questions for
summarization/summarization-llm/deep) are formal rows under the same
run_id, not a separate pilot.

### 4. Row schema, failure classes, resume, traces

One JSONL row per (run_id, benchmark, config, question_id, trial=1):
`benchmark/config/question_id/trial/ok/qtype/f1/recall_hit`,
agent `tokens_in/out`, judge `judge_tokens_in/out`, summarizer
`summarizer_tokens_in/out`, `total_tokens`, `steps`, `tool_calls`
(+names), `wall_s`, `stop`, `err`, `compaction_events`,
`seeded_messages`, `failure_class`, answer/gold excerpts, judge raw,
history size, trace filename. `f1` = token-F1 vs gold (official LoCoMo
auxiliary; recorded for LongMemEval too, judge verdict is primary).
`recall_hit`: evidence session in shown context (raw-retrieval top-5;
full-history/filesystem by construction; no-memory/summarization*/
deep = null, since shown context depends on compaction/retrieval).
Failure class per row: F framework (approval-deferred, stop reasons,
summarization failure, expected compaction absent), M model (judged
wrong, no err), B measurement (judge error, usage missing),
P provider (exception from provider call), null when ok.
Resume: existing (run_id, benchmark, config, question_id) rows are
skipped, never duplicated; cumulative token accounting is over the
whole results file (runner cap parameter set effectively unbounded
after the budget cancellation; accounting unchanged). Provider 429/rate-limit is
a hard stop and the in-flight row is **not** written (resume-safe, no
silent retry; SDK `max_retries=0` as in Stage 0). Traces: slim gzip
per row under `formal/traces-memory/` (journal events, strings >2000
chars truncated with len+sha256, approval tokens scrubbed; dataset
history text is never copied into traces/results beyond 300-char
answer excerpts).

### 5. Carried-over Stage 0 deviations (unchanged)

Judge is gpt-5.6-sol yes/no (official LongMemEval judge gpt-4o;
official LoCoMo scoring token-F1/EM — f1 recorded per row).
No temperature control (adapter exposes none). Measurement hardening:
`stream=False` (usage capture), SDK `max_retries=0`,
`Budget(steps=8, wall_s=900)` per question. Ingestion is adapter-side
state seeding because `Agent.run(prompt)` has no history API;
per-turn `run()` ingestion would cost quadratic tokens and is not
what any shipped preset does. Scores are "<benchmark> subset under
LOOM harness", not official leaderboard numbers.

### 6. Provider outage incident (2026-12-22) and P-row rerun rule

The sub2api endpoint returned sustained 502/524/530 errors starting
~15:13 CST (first isolated P rows in raw-retrieval, then a full outage
during LoCoMo full-history). Because provider-exception rows were
written and deduped by resume, the runner burned through 1,032 rows
(failure_class P, zero tokens, no output) across
full-history/filesystem/summarization/deep/summarization-llm before
manual stop at 16:21. These rows are not measurements. Recovery rule
(applied uniformly, no question selection): all failure_class=P rows
are quarantined verbatim to
`formal/memory-provider-incident-20261222.jsonl` (committed) and
removed from `memory-results.jsonl`; the same preregistered questions
are re-run under the same run_id after the provider recovers.
Valid rows (578 at incident checkpoint) are untouched. Runner
hardening added after the incident (measurement protection, no config
change): 5 consecutive provider-error rows trigger a hard stop, with
the 5th row not written; any P rows written before the stop are
quarantined and re-run under the same rule. A related checkpoint
incident: `git rebase` during a checkpoint replaced
`memory-results.jsonl`, orphaning the runner's append fd (rows went
to a deleted inode); all rows were recovered byte-complete from
`/proc/<pid>/fd` (359/359 unique, token sum matching the run log)
before relaunch. Checkpoints thereafter stop the runner first.
