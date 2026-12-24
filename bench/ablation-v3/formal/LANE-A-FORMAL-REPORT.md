# Lane A（记忆）正式运行报告 — LongMemEval-S + LoCoMo

Run `formal-20261222`, branch `bench/ablation-v3`, model gpt-5.6-sol
(sub2api) for agent/judge/LLM-summarizer. Preregistered lists unchanged
(seed=20261222): LongMemEval-S 60 (6 types × 10), LoCoMo 200 (cat1–4 × 50).
**7 configs** (budget limits cancelled by user 2026-12-22; accounting
retained): no-memory / full-history / raw-retrieval (BM25 top-5) /
filesystem (virtual FS) / summarization (shipped default, sha256
placeholder) / summarization-llm (added, see PROTOCOL-DEVIATIONS.md
memory chapter §3) / deep (defaults; embeds default summarizer).
1,820/1,820 rows, unique, prereg-complete (verified per config).
Raw rows `formal/memory-results.jsonl`, slim gzip traces
`formal/traces-memory/` (1,820 files), ledger `formal/ledger-memory.json`.
Recompute: `python3 bench/adapters/memory/summarize.py
bench/ablation-v3/formal/memory-results.jsonl --ledger
bench/ablation-v3/formal/ledger-memory.json --cap 1000000000000`

## Results (judge ok-rate; tokens = agent+judge+summarizer per question)

| benchmark | config | n | ok% | tok/q | wall mean/p95 (s) | compaction% | recall | f1 | fails F/M |
|---|---|---|---|---|---|---|---|---|---|
| LongMemEval | no-memory | 60 | 11.7 | 434 | 6.13/14.96 | – | – | .086 | 0/53 |
| LongMemEval | full-history | 60 | 80.0 | 104,273 | 10.71/32.58 | – | 1.000 | .382 | 0/12 |
| LongMemEval | raw-retrieval | 60 | 78.3 | 14,322 | 9.93/24.33 | – | .950 | .442 | 0/13 |
| LongMemEval | filesystem | 60 | 80.0 | 104,262 | 6.72/11.35 | – | 1.000 | .491 | 0/12 |
| LongMemEval | summarization | 60 | 8.3 | 4,761 | 16.44/46.10 | 100 | – | .072 | 26/29 |
| LongMemEval | summarization-llm | 60 | 63.3 | 110,337 | 116.20/140.61 | 58.3 | – | .400 | 26/13 |
| LongMemEval | deep | 60 | 8.3 | 4,366 | 13.27/39.14 | 100 | – | .071 | 13/42 |
| LoCoMo | no-memory | 200 | 11.5 | 342 | 6.94/27.07 | – | – | .119 | 0/177 |
| LoCoMo | full-history | 200 | 68.5 | 18,652 | 6.22/20.46 | – | 1.000 | .538 | 0/63 |
| LoCoMo | raw-retrieval | 200 | 56.5 | 3,862 | 6.23/24.98 | – | .838 | .480 | 0/87 |
| LoCoMo | filesystem | 200 | 65.5 | 18,682 | 3.89/12.06 | – | 1.000 | .531 | 0/69 |
| LoCoMo | summarization | 200 | 5.5 | 3,716 | 15.77/37.75 | 100 | – | .053 | 142/47 |
| LoCoMo | summarization-llm | 200 | 42.0 | 26,700 | 64.29/84.86 | 100 | – | .329 | 6/110 |
| LoCoMo | deep | 200 | 7.0 | 3,825 | 13.33/29.15 | 100 | – | .064 | 121/65 |

Total tokens **35,721,378** (agent 27,328,174 + judge 332,365 +
summarizer 8,060,839). No token cap applied (cancelled); figure is
within the Stage 0 6-config extrapolation band (22M floor–61M ceiling)
despite the 7th config, because default-summarization/deep retrieval
loops are re-compacted before reaching the model (cheap, useless).
Failure classes overall: F 334, M 792, B 0, P 0 in final rows
(1,051 provider-incident rows quarantined, see below); the only `err`
in final rows is `stop:steps_exceeded` ×309.

## Findings

1. **Shipped-default summarization is worse than no memory**
   (8.3%/5.5% vs 11.7%/11.5%) and deep inherits it (8.3%/7.0%).
   Compaction fired on 100% of seeded rows (154/497 compaction events
   LME/LoCoMo), but the sha256 placeholder carries no semantics, and
   retrieval is futile: agents called `read_offloaded_history`
   (56/188) + `read_artifact` (55/442), the returned history is
   re-compacted away on the next model call, looping to
   `steps_exceeded` (26/60 LME, 142/200 LoCoMo summarization;
   13/60, 121/200 deep). Mean steps 5.2–6.9 vs 1.0 for all other
   configs. This is the lane's main framework defect: offload
   retrieval and re-compaction compose into a loop that burns steps
   without ever showing the model the retrieved content.
2. **Filesystem = full-history accuracy at full-history token cost**
   (80.0/65.5 vs 80.0/68.5; tok/q within 0.02–0.2%), with lower wall
   latency (system-role injection). It does not save tokens; value is
   persistence semantics only — and only on the virtual FS: the disk
   FS 64K cap + single-file surface cannot ingest these histories at
   all (deviations §2; no framework change made).
3. **Raw BM25 retrieval is the efficiency winner**: LME 78.3% at
   14.3K tok/q (recall@5 .950; −1.7pp vs full at 1/7.3 tokens),
   LoCoMo 56.5% at 3.9K tok/q (recall .838; −12pp vs full at 1/4.8
   tokens). Per plan §2 decision rule, neither filesystem nor
   summarization (either variant) meets "accuracy within 5pp of full
   at significantly lower token/latency": filesystem ties accuracy at
   equal cost, default summarization collapses, LLM summarization
   (below) costs more than full.
4. **LLM summarization recovers much but never pays**: LME 63.3% at
   110K tok/q (more than full-history: summarizer reads ~102K to save
   the agent ~97K, once, per question — no amortization in this
   protocol), wall 116s mean. LoCoMo 42.0% at 26.7K tok/q (full:
   68.5% at 18.7K). Conditional on compaction actually firing:
   LME 21/35 = 60.0%; on 25/60 LME rows the summarizer call itself
   failed (provider 524 timeout on the ~102K-token call), middleware
   swallowed the error and fell back to uncompacted history
   (17/25 = 68.0% ok, classified F) — silent fallback inflates the
   headline and hides provider fragility. LoCoMo summarizer never
   failed (smaller histories), compaction 100%.
   Note the ingestion asymmetry: summarization is charged the full
   history read per question; a deployment that summarizes once and
   answers many questions would amortize, which this benchmark
   protocol does not measure.
5. Qtype: preference is hardest everywhere (full/filesystem/raw
   3/1/3 of 10); knowledge-update is solved by retrieval/filesystem
   (10/10) vs full 8/10; LoCoMo cat2 (temporal) is where LLM summary
   collapses (5/50 vs full 33/50) while cat1 holds up (22/50 vs
   25/50) — dates/ordering are what the summary loses.

## Incidents (all recorded in PROTOCOL-DEVIATIONS.md §6)

- Provider outage 2026-12-22 ~15:13–16:33 CST (502/524/530):
  1,032 zero-token P rows written before manual stop, plus 19 later
  isolated P rows; all 1,051 quarantined verbatim to
  `formal/memory-provider-incident-20261222.jsonl` and the same
  questions re-run under the same run_id. Runner now hard-stops after
  5 consecutive provider errors.
- Checkpoint `git rebase` orphaned the runner's append fd once;
  rows recovered byte-complete from `/proc/<pid>/fd` (359/359).
  Checkpoints thereafter stop the runner first; each checkpoint kill
  re-runs at most one in-flight row (partial spend unrecorded,
  ≤ ~110K tokens worst case in the LLM config, typically <5K).
- Disk: 4.0GB free at start, 11GB at end (external cleanup);
  1.5GB floor never hit. Concurrency 1 throughout.
