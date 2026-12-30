"""The model boundary. The engine never imports a model implementation.

A loomia adapter is expected to wrap the additive hook
``GPT.forward(idx, prefix=None, cache=None, start_pos=0)`` and translate tensors to
plain rows. That hook does not exist in loomia yet, so no live loomia adapter ships
here; ``tests/toy_model.py`` implements this protocol for deterministic tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from loomia_infer.cache import KVCache


@runtime_checkable
class ModelAdapter(Protocol):
    """Single-sequence model contract: logits for every input position."""

    vocab_size: int
    n_layer: int
    kv_dim: int
    max_context: int

    def new_cache(self) -> KVCache:
        """Create an empty cache with this model's geometry."""
        ...

    def forward(
        self,
        tokens: Sequence[int],
        *,
        cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> list[list[float]]:
        """Return (len(tokens), vocab_size) logits; append K/V to cache when given."""
        ...