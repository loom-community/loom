# loomia-infer design — Milestone 1

Status: design artifact only; no implementation has been performed in this milestone.

## 1. Purpose and scope

`loomia-infer` is the inference stage of the teaching lifecycle
`loomia → loomia-train → loomia-infer → loomia-eval`. It makes the mechanisms
behind an inference service readable and reproducible; it is **not a
production-grade inference server** and must not be described as one.

The core implementation target is fewer than 600 lines. The retained scope is:

1. KV cache, with an explicit prefill/decode boundary.
2. Sampling (`temperature`, `top-k`, `top-p`) and token-by-token streaming.
3. A continuous-batching scheduler with bounded active requests and explicit
   admission/backpressure.
4. A minimal OpenAI-compatible HTTP service: `/v1/completions`, including
   streaming responses.
5. Measured TTFT, TPOT, and throughput metrics, with hardware/model/config
   labels.

The engine must use the real served model/checkpoint identity. Random or tiny
overfit weights may demonstrate mechanics and timing, but they are not evidence
of language-model quality.

## 2. Non-goals

Do not add quantization, speculative decoding, tensor parallelism,
FlashAttention, full PagedAttention, multi-model routing, distributed serving,
model training, a broad provider abstraction, or production guarantees such as
high availability, autoscaling, authentication infrastructure, or a security
perimeter. Do not put training logic or a second model implementation into this
repository merely for convenience.

Do not claim real perplexity or useful generation from random weights. Real
PPL/generation demonstrations are blocked until a genuine, license-cleared
`loomia-mini` dataset and trained checkpoint exist. This design does not create
that dataset or checkpoint.

## 3. Repository boundary and local-only constraints

This file is a design artifact under the isolated LOOM worktree, not a newly
created public repository. Future implementation belongs in an independent
`loomia-infer` lane/worktree and must preserve unrelated workspaces.

- Work locally; no push, tag, release, publication, external service call, or
  organization-page change without explicit user authorization.
- Do not install dependencies, run benchmarks, or change existing repositories
  during Milestone 1.
- Keep credentials out of source, specs, state, journals, logs, examples, and
  commits. Configuration comes from explicit arguments or environment variables;
  examples must not print keys or hard-code machine-specific environment paths.
- Preserve the existing LOOM constraints where applicable: Python >=3.11,
  Apache-2.0, readable core, tests written against contracts, and independent
  clean-environment acceptance before any later merge.
- New examples later require synchronized CI, root README, and bilingual docs.
  Design text must distinguish implemented behavior from planned behavior.

## 4. Existing model contract and KV decision

### 4.1 Observed loomia contract

The inspected model is
`/Users/shechengying/workspace/start-up-projects/loom/loomia/src/loomia/model.py`.
Its current public contract is:

- `GPT.forward(idx, prefix=None) -> logits`, with `idx` shaped `(B, T)` and
  logits shaped `(B, T, vocab_size)`.
- `Block.forward(x, cos, sin, prefix_kv=None) -> x` and independent, bias-free
  `q_proj/k_proj/v_proj/o_proj` modules.
- Prefix-Tuning accepts a tensor shaped
  `(n_layer, 2, n_head, prefix_len, head_dim)` or a per-layer `(k, v)` list.
- The current model has no KV-cache API; its generation path is the uncached
  reference. The existing prefix socket is not a replacement for a real-token
  cache because its virtual K/V have different positional and masking semantics.
- The tokenizer is byte-level; weights are a versioned `.pt` containing config
  and `state_dict`. `loomia-train` depends on these contracts.

### 4.2 Decision: prefer additive hooks in loomia core (A)

The preferred design is **A: additive KV hooks in the existing loomia model**,
with default compatibility. The intended public shape is:

```text
GPT.forward(idx, prefix=None, cache=None, start_pos=0) -> logits
```

The exact internal cache object may be refined during implementation, but its
contract must be explicit: per-layer real-token K/V, sequence length/position,
device/dtype compatibility, and a defined ownership/update policy. `cache=None`
must preserve the current behavior and public default path exactly. `start_pos`
must select the correct RoPE positions for the incoming tokens; cached K/V must
already carry the positions used when they were produced.

The hook must be threaded through `GPT`, `Block`, and `Attention` without
breaking the existing `prefix` argument, module names, weight format, or
`loomia-train` wrappers. Prefix and cache composition needs an explicit contract
and tests; it must not silently reinterpret Prefix-Tuning K/V as real cached
tokens. Cache concatenation order, causal masking, and context limits must be
checked rather than assumed.

Advantages: one model implementation, one numerical reference, no copied model
code, and a small, reviewable compatibility change shared with training. Costs:
a public core API change, synchronized loomia/loomia-train documentation and
tests, and careful preservation of the teaching core's line-count/readability
budget.

### 4.3 Independent alternative: infer-owned model (B)

Also evaluate **B: an infer-owned cache-capable model implementation**. This
avoids changing loomia core and can isolate experimental cache mechanics, but
copies or forks model logic and creates risks of RoPE/masking/weight-loading
drift, inconsistent numerics, duplicated fixes, and a misleading second
“official” model. It is not the preferred default.

B may be selected only if an independent compatibility review demonstrates
that A cannot preserve the existing training/prefix contracts or would make the
model core unreadable or violate its size discipline. The comparison must record
the actual API evidence, numerical equivalence, maintenance cost, and impact on
`loomia-train`; it must not be chosen merely to avoid a small additive hook.

### 4.4 Final decision criteria and hard gate

Before implementation is accepted, document A versus B against:

1. unchanged default logits, generation, checkpoint round trips, and existing
   loomia/loomia-train tests;
2. compatible prefix behavior and stable module/weight contracts;
3. cache correctness across prefill, decode, batch sizes, and context boundaries;
4. readable code and the applicable core line budget;
5. no duplicated model implementation unless B has a documented necessity.

**Hard acceptance gate:** cache-on and cache-off logits must match for the same
model, inputs, dtype/device, and positions, within a documented numerical
tolerance justified by the actual computation. Compare complete logits, not only
sampled text. Add a deliberate mutation test that breaks cache concatenation
(for example, wrong order or wrong cached length); the correctness test must
fail under that mutation. A test that passes both before and after the mutation
is not acceptable. Also test wrong `start_pos`, stale cache length, and
cache/prefix misuse.

This gate is a future test requirement, not a claim that tests have been run in
this milestone.

## 5. Public engine contracts

The eventual implementation should expose small, explicit boundaries rather
than a framework:

- **Model adapter:** load a loomia checkpoint/config and expose prefill and
  one-token decode operations. It must report checkpoint identity and reject
  incompatible context/config/cache state.
- **Request:** prompt token IDs or text encoded by loomia's byte tokenizer;
  bounded `max_tokens`; sampling parameters; optional deterministic seed; and
  cancellation/finish state. Invalid parameters fail explicitly.
- **Scheduler:** admit work up to configured limits, maintain per-request cache
  and position state, run prefill separately from decode, and retire completed
  requests without corrupting other requests. Continuous batching means new work
  can join an active batch at a defined scheduling boundary; it does not imply
  PagedAttention or a production scheduler.
- **Sampling:** deterministic greedy behavior at temperature zero; seeded
  sampling reproducibility; explicit handling of `top-k`/`top-p`, empty prompts,
  context exhaustion, and stopping. Streaming emits token deltas and a terminal
  finish reason without duplicating the final token.
- **HTTP:** minimal `/v1/completions` request/response and streaming framing,
  plus explicit error responses for invalid input and unavailable model state.
  Compatibility is limited to the documented subset, not the entire OpenAI API.
- **Metrics:** TTFT is time to the first generated token; TPOT is measured
  per-output-token decode latency after the first token; throughput is generated
  tokens per wall-clock second. Record batch/concurrency, prompt/output lengths,
  model/checkpoint, device, dtype, and configuration. Do not mix prefill and
  decode latency or invent benchmark numbers.

## 6. Data flow

```text
local checkpoint + config
        |
        v
loomia model adapter (shared model under A; documented fork only under B)
        |
request -> tokenizer -> admission queue -> prefill -> per-request KV state
                                                   |
                         scheduler <--- decode <---+
                            |
                  sampler -> token stream -> HTTP response
                            |
                       metrics record
```

The scheduler owns request lifecycle and cache ownership; the model owns tensor
computation. The HTTP layer must not reach into model internals. Eval consumes
the HTTP contract or a local checkpoint independently; Infer must not import
Eval or use evaluation results to alter its serving behavior.

## 7. Test plan and acceptance evidence

Future tests must be contract-based and runnable locally without a provider key:

1. Existing loomia compatibility: default forward/generation/checkpoint tests
   remain unchanged; prefix and training-wrapper tests remain green.
2. Cache equivalence: uncached full-prefix logits versus cached prefill/decode
   logits, including multi-token decode and boundary cases; deliberate cache
   concatenation mutation must fail the test.
3. Position/masking tests: RoPE `start_pos`, causal visibility, cache length,
   context limit, and cache/prefix interaction.
4. Sampling tests: greedy determinism, seeded sampling, top-k/top-p behavior,
   stopping, cancellation, and invalid parameters.
5. Scheduler tests: independent request state, completion/retirement, bounded
   admission, and no cross-request cache leakage.
6. HTTP tests: local request/response and streaming framing, error cases, and
   no credential output.
7. Metrics tests: use controlled clocks/events for definitions; real performance
   numbers require a separate, explicitly authorized measurement run and must
   include environment labels.

Before a later merge, independently rerun the relevant test suite, lint, and
runnable examples in a clean environment. Milestone 1 itself performs no tests,
benchmarks, dependency installation, or implementation.

## 8. Implementation sequence and uncertainty

1. Confirm the actual environment/model/checkpoint identity and repository
   status; inspect the loomia API and training wrappers.
2. Make and document the A/B decision; design the additive cache contract and
   compatibility tests before engine code.
3. Implement cache correctness and its mutation gate.
4. Implement prefill/decode, then sampling/streaming, then continuous batching.
5. Add the minimal HTTP service and measured metrics.
6. Hand the documented endpoint contract to `loomia-eval`; evaluate local
   checkpoints first and the endpoint second.

`loomia-mini` data/checkpoint work may proceed in parallel but must not block
mechanism-only Infer work. The checkpoint, final cache representation, numerical
tolerance, and performance results remain unresolved until measured/verified;
none may be silently assumed.
