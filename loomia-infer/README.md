# loomia-infer

A teaching-scale inference engine: KV cache, prefill/decode, deterministic sampling,
token streaming, iteration-level continuous batching, a minimal OpenAI-compatible
`/v1/completions` endpoint, and TTFT/TPOT/throughput accounting.

**Not production-grade.** No real checkpoint is shipped and **no quality or
performance result is claimed**. See `DESIGN.md` for the full design and the
KV-cache decision record.

## Scope

| In scope                                        | Out of scope                                            |
| ----------------------------------------------- | ------------------------------------------------------- |
| Per-request KV cache + position plumbing        | Quantization, speculative decoding                      |
| Prefill / decode separation                     | Tensor parallelism, FlashAttention, full PagedAttention |
| `temperature` / `top_k` / `top_p` / `seed`      | Multi-model routing, broad provider abstraction         |
| Token-by-token streaming                        | Auth, TLS, HA, autoscaling, distributed serving         |
| Bounded-admission continuous batching           | Fused tensor batching across sequences                  |
| stdlib HTTP `POST /v1/completions` (JSON + SSE) | Training, evaluation, deployment                        |
| TTFT / TPOT / throughput per request            | Leaderboards, benchmark claims                          |

The stdlib-only core is **561 lines** across the runtime modules (budget: under
600); the optional `LoomiaAdapter` boundary adds 202 lines. Runtime dependencies
for the core are **none** beyond Python ≥3.11. Tests use `unittest`; the optional
adapter imports loomia/Torch only at its boundary.

## Layout

```
src/loomia_infer/
  cache.py      KVCache: ordered K/V rows, position checks, capacity rules
  adapter.py    ModelAdapter protocol + optional LoomiaAdapter boundary
  sampling.py   SamplingParams + sample()
  engine.py     Request/Token, prefill then decode, streaming generator
  scheduler.py  admission, per-iteration retirement, refill, backpressure
  metrics.py    RequestTimer -> TTFT/TPOT/throughput
  server.py     ThreadingHTTPServer + /v1/completions (JSON or SSE)
tests/
  toy_model.py      deterministic pure-Python reference adapter (test scaffolding)
  test_*.py         contract tests
  mutate_cache.py   mutation harness for the KV gate
```

## Local commands

Run everything from this directory (`loomia-infer/`):

```sh
# full suite (51 tests)
PYTHONPATH=src python3 -m unittest discover -s tests -t . -v

# the mandatory KV gate alone: cache-off vs cache-on logits equivalence
PYTHONPATH=src python3 -m unittest tests.test_kv_gate -v

# mutation harness: break cache concatenation, expect RED, restore, expect GREEN
PYTHONPATH=src python3 -m tests.mutate_cache

# syntax check
python3 -m compileall -q src tests

# lint (optional; uses the repository ruff config, line-length 100)
ruff check .
```

Serve the endpoint with the deterministic toy adapter (no checkpoint, no network
calls beyond localhost):

```sh
PYTHONPATH=src:tests python3 -c 'from loomia_infer import serve; from toy_model import ToyAdapter; serve(ToyAdapter(vocab_size=256), port=8000)'
```

```sh
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_tokens":8,"temperature":0,"seed":3}'

curl -sN localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_tokens":8,"temperature":0,"seed":3,"stream":true}'
```

The toy adapter emits arbitrary bytes, so returned text is generally not readable
language. That is expected: it exists to make cache/scheduler/streaming behavior
observable, not to generate meaningful output.

## Model boundary (and what is blocked)

The engine never imports a model implementation. It depends only on
`ModelAdapter`:

```python
vocab_size: int; n_layer: int; kv_dim: int; max_context: int
new_cache() -> KVCache
forward(tokens, *, cache=None, start_pos=0) -> list[list[float]]  # (T, vocab_size)
```

This mirrors the additive hook proposed for loomia:
`GPT.forward(idx, prefix=None, cache=None, start_pos=0)`.

`LoomiaAdapter` is the optional concrete boundary for an installed loomia
checkout. It wraps `GPT.forward(idx, prefix=None, cache=None, start_pos=0)` without
copying model code, converts logits to plain Python float rows, and keeps the
loomia tensor cache as a private sidecar on each Infer `KVCache`. Use
`LoomiaAdapter.from_checkpoint(path)` for the versioned `.pt` format; the adapter
reports a non-secret `ModelIdentity`. The Infer core remains importable and
stdlib-only when loomia/Torch is unavailable.

## KV gate and mutation evidence

`tests/test_kv_gate.py` compares **complete logits, position by position**, for
cache-off (one full-sequence forward) against cache-on (prefill + per-token decode)
at tolerance `1e-9`, using the deterministic toy adapter.

`tests/mutate_cache.py` reverses the cached key order inside `KVCache.extend`,
which breaks K/V pairing, then:

1. runs the gate and requires a **non-zero** exit (mutation killed);
2. restores the original file in a `finally` block and verifies it is
   byte-identical;
3. runs the whole suite and requires exit 0.

It exits non-zero if the mutation survives or restoration fails, so a permanently
failing gate cannot masquerade as evidence.

## Metrics

- **TTFT** = first-token time − request start.
- **TPOT** = (last-token time − first-token time) / (output tokens − 1); `0` when
  fewer than two tokens.
- **Throughput** = output tokens / request wall seconds.

`RequestTimer` takes an injectable clock, so the definitions are tested against
controlled readings rather than machine luck. Any published number must also
record model/checkpoint, hardware, dtype, batch/concurrency, and prompt/output
lengths; none are published here.

## Honest limitations

- Iteration-level scheduling, not fused batching: the adapter contract is
  single-sequence, so each running request advances one decode step per iteration.
- The endpoint assumes a byte-level vocabulary (`vocab_size <= 256`), matching
  loomia's tokenizer; larger vocabularies are rejected at server construction.
- One pump thread owns engine stepping; `submit()` relies on GIL-atomic deque
  operations. There is no lock-free multi-worker design here.
- No auth, TLS, rate limiting, timeouts, or persistence. Requests are not logged.
- Pure-Python float math: correctness and clarity are the goal, not speed.
- `loomia-eval` is intentionally not started; evaluation will consume this
  endpoint's public contract.
