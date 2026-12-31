"""Deterministic toy model adapter used as test scaffolding.

This is NOT a copy of loomia's model: it is a tiny pure-Python reference (embedding,
RoPE causal attention, output head) with fixed seeded weights, so cache-on/cache-off
logits can be compared exactly without torch. It implements the same call shape the
additive loomia hook is expected to expose: forward(tokens, cache=..., start_pos=...).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from loomia_infer.cache import KVCache


def _matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [sum(w * x for w, x in zip(row, vec)) for row in matrix]


def _softmax(scores: Sequence[float]) -> list[float]:
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


class ToyAdapter:
    """Two-layer RoPE attention over a 16-token vocabulary, weights from a fixed seed."""

    def __init__(
        self,
        vocab_size: int = 16,
        n_layer: int = 2,
        n_head: int = 2,
        head_dim: int = 2,
        max_context: int = 32,
    ) -> None:
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.head_dim = head_dim
        self.kv_dim = n_head * head_dim
        self.max_context = max_context
        rng = random.Random(1234)

        def matrix(rows: int, cols: int) -> list[list[float]]:
            return [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(rows)]

        self.embed = matrix(vocab_size, self.kv_dim)
        self.out = matrix(self.kv_dim, vocab_size)
        self.wq = [matrix(self.kv_dim, self.kv_dim) for _ in range(n_layer)]
        self.wk = [matrix(self.kv_dim, self.kv_dim) for _ in range(n_layer)]
        self.wv = [matrix(self.kv_dim, self.kv_dim) for _ in range(n_layer)]
        self.wo = [matrix(self.kv_dim, self.kv_dim) for _ in range(n_layer)]

    def new_cache(self) -> KVCache:
        return KVCache(self.n_layer, self.kv_dim, self.max_context)

    def _rope(self, vec: list[float], pos: int) -> list[float]:
        rotated = list(vec)
        for h in range(self.n_head):
            base = h * self.head_dim
            for i in range(0, self.head_dim, 2):
                angle = pos / (10000.0 ** (i / self.head_dim))
                cos, sin = math.cos(angle), math.sin(angle)
                a, b = vec[base + i], vec[base + i + 1]
                rotated[base + i] = a * cos - b * sin
                rotated[base + i + 1] = a * sin + b * cos
        return rotated

    def _attend(self, query: Sequence[float], keys: Sequence[Sequence[float]],
                values: Sequence[Sequence[float]]) -> list[float]:
        head_out: list[float] = []
        for h in range(self.n_head):
            lo, hi = h * self.head_dim, (h + 1) * self.head_dim
            q = query[lo:hi]
            scores = [
                sum(a * b for a, b in zip(q, k[lo:hi])) / math.sqrt(self.head_dim) for k in keys
            ]
            weights = _softmax(scores)
            for d in range(self.head_dim):
                head_out.append(sum(w * v[lo + d] for w, v in zip(weights, values)))
        return head_out

    def forward(
        self,
        tokens: Sequence[int],
        *,
        cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> list[list[float]]:
        """Return logits for every input position, shape (len(tokens), vocab_size)."""
        if not tokens:
            raise ValueError("tokens must be non-empty")
        if cache is None:
            if start_pos != 0:
                raise ValueError("start_pos must be 0 without a cache")
            if len(tokens) > self.max_context:
                raise ValueError("context overflow")
        else:
            cache.check_position(start_pos)
        x = [list(self.embed[t]) for t in tokens]
        for layer in range(self.n_layer):
            q = [self._rope(_matvec(self.wq[layer], xi), start_pos + i) for i, xi in enumerate(x)]
            k = [self._rope(_matvec(self.wk[layer], xi), start_pos + i) for i, xi in enumerate(x)]
            v = [_matvec(self.wv[layer], xi) for xi in x]
            if cache is None:
                ck, cv = k, v
            else:
                ck, cv = cache.extend(layer, k, v)
            attended = [self._attend(qi, ck[: start_pos + i + 1], cv[: start_pos + i + 1])
                        for i, qi in enumerate(q)]
            x = [[a + b for a, b in zip(xi, _matvec(self.wo[layer], ai))]
                 for xi, ai in zip(x, attended)]
        return [_matvec(self.out, xi) for xi in x]