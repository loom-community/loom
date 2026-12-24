# SWE-bench Verified adapter (Lane C, Stage 0)

Preparation only — no formal generation has run. See
`bench/ablation-v3/pilot/LANE-C-REPORT.md` for the execution-site decision,
cost estimate, and open user decisions.

- `sample_prereg.py` — frozen 30-task stratified sample (seed 20261222).
  Metadata via HF datasets-server API (no login); only
  instance_id/repo/difficulty kept, gold fields discarded in memory.
  Output: `bench/ablation-v3/prereg/swe-bench.json`. No post-hoc swaps.
- `adapter.py` — three configs (`coding`, `coding_minus_planning` =
  simple+shell hand-built stack, `coding_plus_filesystem`), shared prompt
  template, auto-approve resume for gated tools, `git add -A` + diff patch
  extraction, predictions.jsonl writer + strict format validator.
- `smoke.py` — offline ScriptedModel smoke (zero cost): all three configs
  fix a synthetic bug, patch applies to a pristine copy, predictions pass
  validation, 8 corrupted-format mutations are rejected.
  Run: `PYTHONPATH=src:bench/adapters/swe uv run --offline --python 3.12 python bench/adapters/swe/smoke.py`
  (server1 system Python is 3.10; LOOM requires >=3.11 — use uv's 3.12.)

Formal run still needs: per-instance official SWE-bench image/checkout at
base_commit, problem_statement loaded at generation time, an execution site
(Mac Docker vs cloud sandbox), and a grading route (sb-cli quota check
first, else local harness). Model key handling differs by site — see report.
