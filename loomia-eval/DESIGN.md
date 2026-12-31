# loomia-eval design — Milestone 1

Status: design artifact only; no implementation, dependency installation,
benchmark, or external evaluation has been performed in this milestone.

## 1. Purpose and scope

`loomia-eval` is the independent evaluation stage of the teaching lifecycle
`loomia → loomia-train → loomia-infer → loomia-eval`. It turns a small,
versioned task set into reproducible scores and a readable report. The core
pipeline is:

```text
Task (JSONL + SHA-256)
  → Adapter (local loomia checkpoint or OpenAI-compatible endpoint)
  → Scorer (PPL/BPB, multiple-choice log-likelihood,
            generation exact/contains)
  → Report (JSON + Markdown, baseline diff, CI regression gate)
```

The teaching implementation is **not production-grade**. It is not a general
benchmark platform, leaderboard, hosted evaluation service, or distributed
evaluation system. Its purpose is to make the measurement contract, data
provenance, scoring math, and regression decision inspectable.

In scope:

1. A small local JSONL task format with a recorded SHA-256 digest.
2. Two adapters: a local loomia checkpoint and the documented
   `loomia-infer` OpenAI-compatible endpoint.
3. Three scorer families: perplexity/bytes-per-byte, multiple-choice
   log-likelihood, and generation exact/contains.
4. JSON and Markdown reports with run metadata, baseline comparison, and a
   defined CI regression gate.
5. Deterministic, offline tests for the contracts and scoring math.

## 2. Non-goals

- LLM-as-judge is not a core scorer.
- No broad benchmark catalog, public leaderboard, automatic dataset download,
  hosted dataset dependency, distributed execution, or production monitoring.
- No subjective quality score, unsupported capability claim, or inferred
  benchmark result. Generation scoring is exact/contains only.
- No training, checkpoint promotion, automatic deployment, or modification of
  Infer's serving behavior from evaluation results.
- No credential collection or logging. Endpoint configuration must not place
  secrets in reports, task files, fixtures, examples, or commits.
- No claim that random or tiny overfit weights demonstrate useful language
  quality. **Real PPL/generation demonstrations are blocked until a genuine,
  license-cleared `loomia-mini` dataset and trained checkpoint exist.** Mechanism
  tests may use deterministic fixtures or tiny weights, clearly labeled as such.

## 3. Independence and the KV decision

Eval is independent of Infer's implementation. It may consume:

- a local checkpoint through loomia's public model/tokenizer contract; or
- Infer's documented HTTP request/response contract.

It must not import Infer's scheduler, cache objects, model internals, or private
helpers. A local-checkpoint run and an endpoint run must record different adapter
identities and must not be silently treated as the same measurement. Endpoint
results depend on the served model, configuration, batching, and transport; local
results depend on the loaded checkpoint and local execution settings.

The shared model decision is **prefer additive KV-cache hooks in loomia core
(option A)**:

```text
GPT.forward(idx, prefix=None, cache=None, start_pos=0) -> logits
```

`cache=None` must preserve the existing default behavior. The hook must retain
checkpoint, prefix, module-name, and `loomia-train` compatibility. The alternative
**option B is an independent infer-owned cache-capable model**; it avoids a core
change but risks copied-model drift and inconsistent numerics. B is acceptable
only if a compatibility review shows that A cannot preserve the existing
contracts, readability, or line-count discipline. The final choice must be
recorded with API evidence, numerical results, maintenance cost, and training
impact.

Eval must not assume which option was chosen. It records the actual model and
adapter identity and evaluates the public contract. The shared hard acceptance
gate remains: **cache-on and cache-off logits must match for identical model,
inputs, positions, dtype/device, within a documented tolerance, and a deliberately
broken cache-concatenation mutation must make the correctness test fail.** Eval
may report an endpoint's behavior, but it does not replace Infer's cache
correctness tests or weaken this gate.

## 4. Local-only constraints and ownership

This document is a design artifact in the isolated LOOM worktree, not a new
public repository. Future implementation belongs in an independent
`loomia-eval` lane/worktree.

- No push, tag, release, publication, external service call, or organization-page
  change without explicit user authorization.
- Milestone 1 does not install dependencies, run benchmarks, create datasets or
  checkpoints, or modify existing repositories.
- Keep unrelated workspaces and the unsent image-studio draft untouched.
- Preserve dirty-worktree ownership: do not clean, overwrite, stage, or commit
  another lane's changes.
- Use explicit arguments or environment variables for configuration; never print
  keys or hard-code machine-specific environment paths.
- Future examples must run offline with deterministic fixtures; real endpoint
  use is opt-in and must identify the endpoint without exposing credentials.
- Before a later merge, independently rerun tests, lint, and relevant examples in
  a clean environment. New public behavior requires synchronized CI, README, and
  bilingual docs.

## 5. Public contracts

These are proposed contracts for the later implementation, not claims of
existing code.

### 5.1 Task

A task file is local JSONL. Each record has a stable `id`, a `kind`
(`ppl_bpb`, `multiple_choice`, or `generation`), the inputs required by that
kind, and the expected target/answer where applicable. The runner records:

- the file's SHA-256 digest;
- task schema version and task count;
- seed and scoring configuration;
- model/checkpoint identity or endpoint identity;
- adapter kind, environment metadata, and run timestamp.

Malformed records, duplicate IDs, unknown kinds, missing targets, and digest
mismatches fail explicitly. The digest identifies the exact bytes evaluated; it
is not a claim of dataset licensing or quality. Dataset provenance and license
must be recorded separately before real `loomia-mini` evaluation.

### 5.2 Adapter

The adapter boundary exposes only the operations needed by the selected scorer:

- local checkpoint: load the declared loomia config/checkpoint and provide token
  sequences/logits or log-probabilities through the public model contract;
- endpoint: call the documented OpenAI-compatible completion contract and return
  generated text plus whatever token-level information the endpoint actually
  exposes.

The adapter reports its identity and capabilities. If an endpoint does not expose
the log-probabilities required for PPL/BPB or multiple-choice log-likelihood,
the scorer must mark that metric unsupported for that run. It must not substitute
a text-only approximation or silently switch to a different model. Cancellation,
timeouts, invalid responses, and unavailable checkpoints produce explicit errors.

### 5.3 Scorer

- **PPL/BPB:** compute from token log-probabilities with an explicit reduction,
  byte count, and handling of empty/invalid sequences. Record the formula and
  denominator in the report; do not mix token-average and byte-average metrics.
- **Multiple-choice log-likelihood:** score each declared choice under the same
  conditioning and normalization rule; select by the documented rule and report
  ties/unsupported cases rather than inventing a judge.
- **Generation exact/contains:** compare generated text with the declared target
  using the documented exact or containment rule. Record normalization choices;
  no semantic or LLM-judge score is implied.

Every scorer returns a value or an explicit unsupported/error status, together
with the inputs/config needed to reproduce the calculation. Aggregation must not
hide failed tasks or average incompatible metrics.

### 5.4 Report and regression gate

The report has a machine-readable JSON form and a human-readable Markdown form
derived from the same results. It includes task digest, run metadata, per-task
outcomes, aggregate metrics, unsupported/error counts, and baseline comparison.

A baseline is a recorded report with compatible task/schema/scorer configuration.
The diff identifies added/removed tasks, changed values, and missing metrics.
The CI gate fails on a defined regression: a required metric worsens beyond its
recorded tolerance, a required task/metric disappears, or the run is incomplete.
Thresholds and metric direction must be explicit; there is no universal default
threshold until a real baseline exists. A failed or unsupported required metric
must not be reported as a pass.

## 6. Data flow

```text
local JSONL task bytes ── SHA-256 ──┐
                                  v
                            Task validation
                                  |
                    ┌─────────────┴─────────────┐
                    v                           v
          local checkpoint adapter      Infer HTTP adapter
                    |                           |
                    └─────────────┬─────────────┘
                                  v
                         capability check
                                  |
                                  v
                              Scorer
                                  |
                                  v
                    results + run metadata
                                  |
                    ┌─────────────┴─────────────┐
                    v                           v
              JSON report                Markdown report
                    |
                    v
          baseline diff → CI regression decision
```

Eval reads the public checkpoint or endpoint contract. It never reaches into
Infer's KV cache or scheduler. Infer does not import Eval. Baseline comparison is
a reporting decision, not an automatic model-promotion or deployment mechanism.

## 7. Test plan

Future tests must be local and deterministic:

1. **Task contract:** valid JSONL, SHA-256 stability, tamper detection, duplicate
   IDs, malformed records, unknown kinds, and missing targets.
2. **Local adapter:** checkpoint/config identity, deterministic logits or
   log-probabilities, context limits, and explicit failure for incompatible or
   missing checkpoints.
3. **Endpoint adapter:** use a local fake OpenAI-compatible server for request,
   response, streaming/non-streaming handling, errors, timeouts, and capability
   reporting. No external provider is contacted by tests.
4. **Scorer math:** hand-checkable PPL/BPB examples, byte denominators,
   multiple-choice normalization/ties, exact/contains cases, empty sequences,
   and unsupported log-probability capabilities.
5. **Report:** JSON/Markdown consistency, metadata completeness, per-task failure
   visibility, reproducibility with fixed inputs/seed, and no credential output.
6. **Regression gate:** improved, unchanged, worsened, missing, and incompatible
   baseline cases; required metrics fail closed rather than silently passing.
7. **Independence:** local and endpoint adapters can be exercised separately;
   Eval does not import Infer internals or assume a cache implementation.

The cache equivalence and deliberate concatenation-mutation gate belongs to the
shared model/Infer acceptance plan and must be verified before endpoint results
are trusted. Milestone 1 runs none of these tests.

## 8. Implementation sequence and unresolved questions

1. Complete Infer's cache correctness gate and public endpoint contract first.
2. Implement Task validation and digest recording.
3. Implement the local checkpoint adapter and scorer math tests.
4. Implement JSON/Markdown reporting and baseline diff/regression gate.
5. Implement the endpoint adapter against a local fake server, then exercise the
   real Infer endpoint in an explicitly authorized local run.
6. Only after a genuine `loomia-mini` checkpoint exists, run and label real
   PPL/generation measurements; preserve raw outputs and environment metadata.

Unresolved items must be verified rather than guessed: dataset license and
provenance, checkpoint identity, tokenizer/context behavior, endpoint
log-probability support, multiple-choice normalization, metric tolerances, and
the first real baseline. None is established by this design artifact.
