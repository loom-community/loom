# loomia-eval

`loomia-eval` is a small, local-only evaluation framework for the teaching
lifecycle `loomia → loomia-train → loomia-infer → loomia-eval`. It fixes the
exact task-file bytes with SHA-256, runs explicitly declared scorer operations
through an adapter boundary, and emits deterministic JSON and Markdown reports.
It is not production infrastructure or a quality leaderboard.

## Exact offline commands

From this directory:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -t .
PYTHONPATH=src python3 -m compileall -q src tests
PYTHONPATH=src python3 -m loomia_eval.cli \
  --tasks fixtures/tiny_tasks.jsonl \
  --checkpoint fixtures/tiny_checkpoint.json \
  --seed 17 \
  --config-json '{"scorer":"fixture-v1"}' \
  --json-out /tmp/loomia-eval.json \
  --markdown-out /tmp/loomia-eval.md
```

The command uses only the deterministic fixture and does not contact a network.
The fixture is mechanism/test data, not a trained model or a benchmark claim.
To fix the task bytes before a run, add `--expected-sha256` with the digest
printed by:

```sh
shasum -a 256 fixtures/tiny_tasks.jsonl
```

For a baseline gate, first write a report, then run another report with
`--baseline /tmp/loomia-eval.json`, required metrics, and explicit tolerances:

```sh
PYTHONPATH=src python3 -m loomia_eval.cli \
  --tasks fixtures/tiny_tasks.jsonl \
  --checkpoint fixtures/tiny_checkpoint.json \
  --seed 17 \
  --baseline /tmp/loomia-eval.json \
  --required-metric ppl --tolerance ppl=0.0 \
  --required-metric bpb --tolerance bpb=0.0 \
  --required-metric multiple_choice_accuracy --tolerance multiple_choice_accuracy=0.0 \
  --required-metric generation_contains_accuracy --tolerance generation_contains_accuracy=0.0 \
  --json-out /tmp/loomia-eval-gated.json \
  --markdown-out /tmp/loomia-eval-gated.md
```

The gate exits `0` only when the compatible baseline and every required metric
satisfy its explicit tolerance; it exits `1` for a regression/incomplete run
and `2` for invalid inputs. There is no implicit universal threshold.

## Task JSONL schema

Each nonblank line is one JSON object. IDs are unique. Supported records are:

```json
{"id":"p1","kind":"ppl_bpb","tokens":[1,2,3],"byte_count":3}
{"id":"m1","kind":"multiple_choice","context":"2+2=","choices":["3","4"],"answer":1}
{"id":"g1","kind":"generation","prompt":"hello","target":"world","mode":"contains","max_tokens":32}
```

`ppl_bpb` requires nonnegative integer tokens and a nonnegative byte count;
empty token sequences and zero bytes are accepted by schema validation but
produce an explicit scorer error rather than `NaN` or a fabricated score.
Multiple-choice uses summed choice log-likelihood and chooses the lowest index
on ties. Generation supports literal `exact` and `contains` only, with no
normalization or semantic judge.

`TaskSet.load` records the SHA-256 of the exact input bytes, schema version,
and task count. `--expected-sha256` fails closed on any digest mismatch.
Malformed JSON, blank lines, duplicate IDs, unknown kinds, missing fields, and
invalid types fail explicitly.

## Adapter contract

The public adapter protocol exposes only:

- `token_logprobs(tokens)` for PPL/BPB;
- `choice_loglikelihood(context, choice)` for multiple choice;
- `generate(prompt, max_tokens, seed)` for literal generation;
- a non-secret identity and declared capability set.

`LocalCheckpointAdapter` reads the small `loomia-eval-checkpoint-v1` JSON
interchange format used by the deterministic fixture. It does **not** claim to
load a genuine trained `.pt` checkpoint. A future real adapter must use
loomia's public model/tokenizer contract and preserve checkpoint identity.

`OpenAICompatibleAdapter` is a narrow `/v1/completions` boundary. Network is
disabled by default and every endpoint call requires `allow_network=True`.
Without opt-in, no URL operation is attempted. The minimal endpoint contract
declares generation only; PPL/BPB and multiple-choice remain explicitly
unsupported unless an endpoint contract is extended to expose token-level
log-probabilities. Credentials are accepted only from an explicit argument or
the `OPENAI_API_KEY` environment variable and are never placed in identities,
tasks, or reports. Tests never call an external endpoint.

## Reports and reproducibility

Reports are derived from one result list and contain:

- exact task manifest and adapter identity;
- seed, JSON configuration snapshot, and Python environment metadata;
- per-task `ok`, `unsupported`, or `error` outcomes;
- PPL/BPB, multiple-choice accuracy, and exact/contains aggregate metrics;
- a baseline diff identifying incompatibilities, added/removed tasks, missing
  metrics, and changed values.

`render_json(report)` and `render_markdown(report)` derive both formats from the
same object. Wall-clock timestamps are omitted unless explicitly supplied, so
fixed task bytes, adapter fixture, seed, config, and timestamp produce stable
reports. The report includes formulas and denominators: PPL is
`exp(-sum(logprob)/tokens)`, and BPB is
`-sum(logprob)/(ln(2)*bytes)`.

A fixture report contains the same aggregate values in either format:

```json
{
  "metrics": {
    "bpb": 0.2885390081777927,
    "generation_contains_accuracy": 1.0,
    "multiple_choice_accuracy": 1.0,
    "ppl": 1.2214027581601699
  },
  "summary": { "error": 0, "ok": 3, "total": 3, "unsupported": 0 }
}
```

The Markdown report renders the metrics as a table (`Metric | Value`) and adds
one row per task plus a `Baseline diff` section when `--baseline` is supplied.

## Scope and non-goals

This package intentionally excludes LLM-as-judge, broad benchmark catalogs,
leaderboards, data downloads, hosted datasets, distributed execution, training,
checkpoint promotion, deployment, telemetry, and production monitoring. It does
not import `loomia-infer` internals and does not inspect Infer caches or
schedulers. Infer's cache-on/cache-off equivalence and deliberate mutation gate
remain Infer/model acceptance requirements.

Meaningful PPL or generation quality/performance claims are unavailable until a
genuine, license-cleared `loomia-mini` dataset and trained checkpoint exist.
The included tiny fixture verifies mechanics only; it must not be presented as
language-quality evidence. Real checkpoint integration also remains blocked on
an agreed loomia public cache/model/tokenizer contract and checkpoint identity.
