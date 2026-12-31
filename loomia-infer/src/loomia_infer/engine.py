"""Prefill/decode engine with token streaming. One request owns one KV cache."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass, field

from loomia_infer.adapter import ModelAdapter
from loomia_infer.sampling import SamplingParams, sample


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    params: SamplingParams = field(default_factory=SamplingParams)
    request_id: str = "req"


@dataclass(frozen=True)
class Token:
    index: int
    token_id: int


class Engine:
    """Drives one request: prefill the prompt, then decode one token per step."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.adapter = adapter

    def generate(self, request: Request) -> Iterator[Token]:
        adapter = self.adapter
        prompt, params = request.prompt, request.params
        if not prompt:
            raise ValueError("prompt must be non-empty")
        if any(not 0 <= t < adapter.vocab_size for t in prompt):
            raise ValueError("prompt contains a token id outside the vocabulary")
        if len(prompt) + params.max_tokens > adapter.max_context:
            raise ValueError("prompt plus max_tokens exceeds the model context")

        cache = adapter.new_cache()
        rng = random.Random(params.seed)
        logits = adapter.forward(prompt, cache=cache, start_pos=0)[-1]
        for index in range(params.max_tokens):
            token_id = sample(logits, params, rng)
            if token_id in params.stop:
                return
            yield Token(index=index, token_id=token_id)
            if index + 1 == params.max_tokens:
                return
            logits = adapter.forward([token_id], cache=cache, start_pos=cache.length)[-1]