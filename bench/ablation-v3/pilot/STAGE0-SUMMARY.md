# Ablation v3 Stage 0 summary (2026-12-22)

Preregistration (seed=20261222, committed ac60f54 before formal run; no formal run yet):
LongMemEval-S 60, LoCoMo 200, tau2 retail30+airline20, BFCL base50+long_context50,
SWE-bench Verified 30. Adapters in bench/adapters/{memory,tools,swe}/.

Pilot measured (recomputed from JSONL by coordinator):
- Memory (20 rows, 607,997 tokens): LME full-history 3/4 (104,365 tok_in/q),
  raw-retrieval 3/4 (15,148, recall@5 4/4); LoCoMo filesystem 4/6 (17,846),
  raw-retrieval 3/6 (3,526, recall 5/6). Lane total incl. smoke 612,884.
- Tools (9 rows, agent 326,399 + user-sim 17,346 tokens): tau2 retail simple 3/3
  (42,921/session), planning 2/3 (23,900/session); BFCL base simple 1/3
  (41,978/session, wall mean 110.6s). One in-flight BFCL long_context session
  was terminated unaccounted (unknown tokens).
- SWE: preparation only, offline smoke pass, zero generation spend.
Pilot total accounted: ~957k tokens (cap 3M).

Formal-run extrapolation (pilot-based, wide ranges where configs unmeasured):
| Lane | Scope | Tokens | Wall |
|---|---|---|---|
| Memory | LME 60x6 + LoCoMo 200x6 | 22M (floor) - 61M (ceiling; summarization/deep unmeasured) | serial 1.5-3h |
| Tools | tau2 450 sessions + BFCL 300 sessions | 30-47M (excl. NL judge) | concurrency3 ~5.5h |
| SWE | 30x3 configs | input ~13.5-27M; $90-270 at $1-3/run, cap $300 suggested | serial 7.5-30h (Mac) |
Total: roughly 65-135M tokens. Recommended approval cap: 120M tokens + SWE $300,
with a hard stop-and-report at 80% of cap; or first run summarization/deep memory
probe (2 questions each) + SWE 1x3 pilot to tighten the range before locking.

Open decisions: tau2 NL judge gpt-4.1 unreachable on endpoint (99/450 sessions
affected); SWE execution site (Mac Docker specs / sb-cli key+quota / Modal);
sub2api unit price unknown (token cap is the controllable budget).
Details: LANE-A/B/C-REPORT.md in this directory.
