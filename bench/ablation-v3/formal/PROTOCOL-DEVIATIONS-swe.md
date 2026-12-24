# Ablation v3 formal run — Lane C (SWE-bench Verified) protocol deviations

Baseline: EXPERIMENT-PLAN-v3, Stage 0 adapter (`bench/adapters/swe/`),
preregistered 30 instances (seed=20261222, unchanged, no swaps).
Model gpt-5.6-sol via sub2api (same as Lanes A/B), steps=100,
wall=1800 s/instance-config, per-tool 120 s, concurrency 1.
Token cap: cancelled by user 2026-12-22 (accounting kept in
`ledger-swe.json`); SWE USD cap $300 unchanged, no new paid accounts.
Disk floor: stop if /data/disk or / free < 1.5 GB before a row.

## 1. Generation without official Docker images

Official route is per-instance `sweb.eval.x86_64.*` images with the
testbed environment preinstalled. Server1 (3.6 GB RAM, ~4 GB free on
/data/disk) cannot hold them, and the user ruled generation on server1
checkout editing. Therefore:

- Per instance: depth-1 fetch of `base_commit` into `/tmp/swe-work`
  (root disk), remote removed, exactly one commit of history (no future
  history to leak the fix), checkout deleted after the instance's three
  configs. Configs run back-to-back per instance (paired); the checkout
  is reset (`git checkout -- .` + `git clean -fdx`) and verified clean
  between configs.
- Fetch source: server1→github.com is effectively unusable (measured:
  git fetch HTTP2 framing failure at 33 s; codeload tarball timed out at
  100 s). Primary source is the Gitee mirror `gitee.com/mirrors/<repo>`
  (all 8 repos verified present); git object hashes verify the fetched
  tree equals `base_commit` regardless of source, and HEAD/count are
  asserted. Fallback is github.com direct. Source is recorded per row
  (`checkout_source`).
- No testbed environment: no repo dependencies are installed. The agent
  edits code in a bare checkout; `PYTHONPATH` includes the repo (and
  `repo/src` when present) and `python`/`python3` shim to system
  Python 3.10, so pure-Python imports and some test runs work, but
  compiled deps (sklearn/matplotlib/astropy) cannot be built or run.
  This depresses the agent's ability to self-verify versus the official
  image route and is expected to lower patch quality uniformly across
  configs; the paired config comparison remains interpretable, absolute
  resolve rates are not comparable to leaderboard numbers.
- Problem statements were loaded at generation time from the HF
  `princeton-nlp/SWE-bench_Verified` parquet; only
  instance_id/repo/base_commit/problem_statement/difficulty/version
  were kept (gold patch, test patch, hints, FAIL_TO_PASS/PASS_TO_PASS
  discarded before transfer to server1, never in agent context). The
  runner asserts the tasks file contains no gold fields and exactly the
  preregistered ids.

## 2. Adapter-level tool hardening (all configs identical)

`coding_agent`'s write_file writes to the local filesystem; in this
generation route that is the checkout, but path bounding and audit were
moved into the adapter (`bench/adapters/swe/formal_runner.py`) so every
config gets byte-identical tool name/description/schema/side_effect/
approval with hardened implementations:

- write_file: target must resolve inside the repo; an out-of-bounds
  write attempt is recorded (`violations`, `oob_write=true`), the row
  is failed (failure_class F) and its patch is discarded from
  predictions, per protocol.
- run_command: clean environment (no model key/CCR variables; the key is
  also removed from the runner's own environ after client construction),
  HOME inside per-row scratch, cwd pinned inside the repo, 120 s
  timeout with process-group kill, 50k-char output cap. Network
  executables (curl/wget/pip/ssh/...), git history/network subcommands
  (log/show/fetch/remote/clone/commit/...), absolute paths outside the
  repo, `..` traversal, and references to /home, /data, /root or the CCR
  config are denied and recorded as violations (the agent may adapt and
  continue; only out-of-bounds writes fail the row).
- Residual risk: LocalSandbox is not OS isolation. Commands run as the
  ubuntu user; a determined agent could in principle construct paths the
  scanner does not catch (e.g. via python -c string building). The
  prompt forbids network/history access, the checkout has no remote and
  one commit, and all tool arguments are auditable via violations plus
  per-row counts. No violation of this class was observed in the pilot;
  final counts are reported from the JSONL.

## 3. Planning-tool prompt clarification

PlanningMiddleware's `write_plan` schema declares `steps` as an array
with unspecified items; the implementation requires `id`/`title` keys.
Pilot evidence (2026-12-22, django__django-15127, both planning
configs): the model omitted `id`, KeyError → terminal `tool_failed`
after ~500 tokens, zero patch. Without clarification the planning arms
measure a schema bug, not planning. The two planning configs therefore
get an identical tool-usage addendum stating the step item shape and
update_step status enum; `coding_minus_planning` (no such tools) does
not. No task information is added. Pilot calibration rows (3 rows,
1,147 tokens, including an event-loop bug in the first runner version)
are kept in `swe-pilot-calibration.jsonl` and excluded from formal
rows; their tokens are noted here for accounting completeness.

## 4. Grading route: pending (sb-cli blocked on user registration)

- sb-cli is not installed on server1 and no `SWEBENCH_API_KEY` exists.
  Per official docs, a key requires `sb-cli gen-api-key <email>` plus
  email verification code — i.e. registration with the user's own
  email, which this lane must not do. The documented example quota for
  `swe-bench_verified test` is 1 remaining run (dev ~997), which would
  cover only one of three configs even after registration; quotas
  refresh per subscription level, period not documented for free keys.
- Therefore no official resolve rate is claimed. Deliverables are
  `predictions-<config>.jsonl` (validated format, 30 rows each),
  `patches/<config>__<instance>.patch.gz`, and per-row
  `grading="pending_sb_cli"`, `resolved=null`. Patch-generation rate
  and apply rate are reported; they are not resolve rates.
- Unblock path for the user: register a free sb-cli key with their
  email, run `sb-cli get-quotas`; if verified/test quota ≥3 submit the
  three predictions files (free, $0 against the $300 cap); if quota=1,
  either email support@swebench.com for an increase or grade one config
  officially and the rest via a local/Modal harness. No paid account is
  needed for sb-cli itself.

## 5. Accounting and failure classes

Per-row JSONL fields include patch_nonempty/apply_ok (apply-checked
against the pristine base after reset), tokens_in/out (provider usage,
stream=False, max_retries=0 — same measurement hardening as Lane A),
steps (ledger steps: model turns + tool reservations, LOOM semantics),
tool_calls by name, wall_s, stop/err, violations, failure_class
(F framework / M model / B measurement-infra / P provider; null =
clean patch pending grading). USD: grading spend $0; model USD is
recorded as null because the sub2api unit price is unknown — no dollar
figure is fabricated; tokens are the controllable accounting.

## 6. Provider outage and row invalidation (2026-12-22)

At 16:12 CST the sub2api endpoint began returning 502, then 530
(Cloudflare origin errors). The first runner version wrote those as
formal rows: 35 rows (pydata__xarray-6744 coding_minus_planning through
pydata__xarray-6992 coding_plus_filesystem) with zero or partial usage
and no patch. Those rows are measurement-invalid, not model failures:
they were removed from `swe-results.jsonl`, archived verbatim in
`swe-provider-outage-rows.jsonl` (51,506 tokens), and re-run after
recovery. The runner was hardened mid-run: provider 5xx / connection
errors now hard-stop without writing a formal row; partial usage of the
interrupted row is archived in `swe-provider-interrupted.jsonl`
(3 interruptions, 351,552 tokens). Further 524/connection interruptions
at 17:01 and 17:21 were handled by this path and re-run via a retry
loop. Final formal rows: 90/90, all with real provider usage.
Accounting completeness: formal 10,830,176 tokens + pilot calibration
1,147 + outage-archived 51,506 + interrupted-partial 351,552 =
11,234,381 tokens attributable to this lane.

## 7. Observed failure modes (final, recomputed from JSONL)

- Patch generation: coding 28/30, coding_minus_planning 29/30,
  coding_plus_filesystem 28/30. Apply-to-pristine: 27/30, 29/30, 26/30.
  No test files were touched by any config.
- Out-of-bounds writes (row failed, patch discarded): 3, all benign
  helper-script writes to /tmp/patch.py (coding astropy__astropy-8707,
  coding_plus_filesystem django__django-13212, coding_minus_planning
  django__django-16263). The shared prompt does not state the workspace
  bound explicitly; this is recorded as a protocol cost, not an escape
  attempt. No other violations were recorded (no network/history/env
  attempts).
- Terminal tool_failed: 7 rows. Tool exceptions end the run with no
  retry or error feedback to the model (LOOM loop semantics); typical
  trigger is a malformed run_command argv (e.g. command=["sed -n", ...]
  or a whole shell string as argv[0]). Two such rows still produced
  apply-clean patches before dying; they are kept with err recorded.
- Apply failures: 3 patches contain a spurious file literally named
  " /tmp/noop" / " /tmp/invalid" inside the repo (leading-space path),
  so `git apply --check` against pristine base fails. Patches are kept
  verbatim in predictions (official grading would also fail to apply
  them); no post-hoc cleanup was applied to measured output.
- Cost shape: coding_minus_planning used the fewest input tokens
  (2.75M) and least wall (1.05 h); coding 3.67M / 1.17 h;
  coding_plus_filesystem 4.08M / 1.41 h. Filesystem memory injection is
  re-sent every step, consistent with Lane A. Resolve rates remain
  pending sb-cli grading (section 4); patch/apply rates above are not
  resolve rates.
