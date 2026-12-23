# LOOM middleware ablation v3 — formal report (2026-12-23)

Mainstream-benchmark subsets under the LOOM harness (not official leaderboard
scores). Preregistered subsets, seed=20261222, unchanged throughout:
LongMemEval-S 60, LoCoMo 200, tau2 retail30+airline20, BFCL v3
multi_turn base50+long_context50, SWE-bench Verified 30. Model gpt-5.6-sol
via sub2api for agent/user-sim/judge roles as recorded per lane. Baseline
loom 597302a (0.0.10); no framework code was changed for the formal run —
all fixes were adapter/protocol level (see formal/PROTOCOL-DEVIATIONS*.md).
Token cap was cancelled by the user mid-run; accounting was kept in full.

Independent recomputation: row counts and per-cell ok counts below were
recomputed from the three formal JSONL files by the coordinator and match
the lane reports. Lane summarize scripts:
`bench/adapters/memory/summarize.py`, `bench/adapters/tools/summarize_formal.py`,
SWE ledger `formal/ledger-swe.json`.

## Budget ledger (actuals)

| Lane | Formal tokens | incl. pilot/outage archive | USD |
|---|---:|---:|---:|
| A memory (1,820 rows) | 35,721,378 | ~36.3M | — |
| B tools (750 sessions) | 62,844,875 | 63,232,521 | — |
| C SWE (90 runs) | 10,830,176 | 11,234,381 | $0 spent of $300 |
| **Total** | **109,396,429** | **~110.8M** | sub2api unit price unknown; no USD figure fabricated |

Within the Stage-0 extrapolation (65–135M) and under the originally
approved 120M. Lane B exceeded its own 30–47M extrapolation (BFCL loop
explosions, deep long failing runs) — noted, not blocking per user ruling.

## Results

### Memory (ok% ; tokens/question)
| | no-mem | full | raw-retrieval | filesystem | summarization | summarization-llm | deep |
|---|---:|---:|---:|---:|---:|---:|---:|
| LongMemEval (60) | 11.7 | 80.0 | 78.3 @14.3K | 80.0 @104K | 8.3 | 63.3 @110K | 8.3 |
| LoCoMo (200) | 11.5 | 68.5 | 56.5 @3.9K | 65.5 @18.7K | 5.5 | 42.0 @26.7K | 7.0 |

Compaction triggered in 100% of summarization/deep rows (multi-message
seeding). Raw BM25 retrieval is the efficiency winner (LME −1.7pp at
1/7.3 the tokens). Filesystem matches full-history accuracy at identical
token cost (memory re-injected every call; virtual FS, disk 64K cap
documented as deviation).

### Tools
tau2 (DB×COMMUNICATE basis; 99 sessions NL-unjudged, judge endpoint
unreachable, not substituted): retail pass^1 simple .767 / planning .833 /
deep .000 (pass^3 .667/.667/0); airline pass^1 .700/.800/.200
(pass^3 .650/.650/.050).
BFCL v3 (official checker): base simple .380 / planning .420 /
summarization .300; long_context .420/.380/.060.

### SWE-bench Verified subset (generation only, resolve pending sb-cli)
coding patch 28/30 apply-clean 27/30; coding−planning 29/30, 29/30,
cheapest; coding+filesystem 28/30, 26/30, most expensive. $0 spent.
Grading blocked on user registering a free sb-cli key (email verification;
verified-test quota may be 1 < 3 configs). Predictions for all three
configs are committed under formal/predictions-*.jsonl. Generation used
base_commit checkouts without official Docker images (deviation recorded);
absolute resolve rate will not be leaderboard-comparable, paired config
comparison remains interpretable.

## Hypothesis verdicts (preregistered criteria, plan v3 §6)

- **H1 planning — not supported.** tau2 pass^1 +6.6pp (retail) / +10pp
  (airline) but pass^3 identical; BFCL base +4pp, long_context −4pp;
  token overhead +5% to +39%. Below the 10pp preregistered bar on the
  primary reliability metric.
- **H2 filesystem — capability yes, value claim not supported.** Far above
  no-memory, but accuracy and token cost equal full-history; it does not
  meet "accuracy within 5pp at significantly lower token/latency".
- **H3 summarization — not supported; shipped default is harmful.**
  Default (hash placeholder) scores below no-memory on both memory sets
  and collapses BFCL long_context (.060); retrieved history is
  re-compacted next turn, producing a futile loop to steps_exceeded.
  LLM-summarizer variant recovers much accuracy but costs more per
  question than full history (no amortisation) and silently swallows
  summarizer timeouts, falling back to full history.
- **H4 deep ≈ sum of layers — not supported; severe negative interaction.**
  Deep inherits the summarization defect: tau2 retail 1/90 sessions,
  memory scores at/below no-memory, far below its best single layer.
  A second defect compounds it in tool settings: compaction tail slicing
  can orphan tool messages, which the endpoint rejects (502).
- **H5 coding preset — insufficient evidence.** Resolve rate unjudged
  (sb-cli key/quota). Patch generation is strong across configs;
  minus-planning generated the most apply-clean patches at lowest cost.
  Termination is not clean: 7/90 runs died terminally on tool exceptions
  with no error feedback to the model.

## Failure taxonomy (formal rows)
Memory F334/M792/B0/P0; Tools ok353/M192/F194/P11; SWE F10, clean patches
pending grading 80. Provider outages (2026-12-22) contaminated rows in all
lanes; they were quarantined to archive JSONL and rerun under uniform
rules, no task substitution. Framework defects found, in priority order:
(1) compaction re-compacts retrieved history (futile loop);
(2) compaction tail can orphan tool messages → endpoint 502;
(3) summarizer failures silently swallowed;
(4) filesystem memory re-injection makes token cost = full history;
(5) tool exceptions terminate runs without model-visible error;
(6) write_plan schema leaves step shape undefined (adapter prompt clarified).

## Scope boundary
Single model, preregistered subsets (not full benchmarks), adapter-mediated
protocols with recorded deviations, tau2 NL component unjudged, SWE resolve
unjudged. Conclusions hold for these subsets under the LOOM harness at
0.0.10; they are directional for other models/tasks, not leaderboard claims.
