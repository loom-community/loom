"""Deterministic sampling: temperature, top-k, top-p, and a per-request seeded RNG."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingParams:
    """Request-level controls. temperature=0 means greedy; top_k=0 disables top-k."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None
    max_tokens: int = 64
    stop: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")


def sample(logits: Sequence[float], params: SamplingParams, rng: random.Random) -> int:
    """Pick one token id. Greedy when temperature is 0 or top_k is 1."""
    if not logits:
        raise ValueError("logits must be non-empty")
    if params.temperature == 0.0 or params.top_k == 1:
        return max(range(len(logits)), key=lambda i: logits[i])

    ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    if params.top_k:
        ranked = ranked[: params.top_k]
    scaled = [logits[i] / params.temperature for i in ranked]
    top = max(scaled)
    weights = [math.exp(s - top) for s in scaled]
    total = sum(weights)
    probs = [w / total for w in weights]

    if params.top_p < 1.0:
        cumulative, keep = 0.0, 0
        for p in probs:
            cumulative += p
            keep += 1
            if cumulative >= params.top_p:
                break
        ranked, probs = ranked[:keep], probs[:keep]
        total = sum(probs)
        probs = [p / total for p in probs]

    draw = rng.random() * sum(probs)
    cumulative = 0.0
    for token, p in zip(ranked, probs):
        cumulative += p
        if draw < cumulative:
            return token
    return ranked[-1]