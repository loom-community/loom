"""Per-request KV cache: real-token K/V rows in position order, plus position checks.

The engine owns the cache; the model adapter only appends the rows it computed and
reads back the ordered context. Rows are plain nested lists so the engine needs no
tensor library. A real loomia hook maps its per-layer K/V tensors onto this shape.
"""

from __future__ import annotations

from collections.abc import Sequence

Rows = Sequence[Sequence[float]]


class KVCache:
    """Append-only K/V storage for one request, indexed by layer then position."""

    def __init__(self, n_layer: int, kv_dim: int, max_context: int) -> None:
        if n_layer <= 0 or kv_dim <= 0 or max_context <= 0:
            raise ValueError("n_layer, kv_dim and max_context must be positive")
        self.n_layer = n_layer
        self.kv_dim = kv_dim
        self.max_context = max_context
        self._keys: list[list[Sequence[float]]] = [[] for _ in range(n_layer)]
        self._values: list[list[Sequence[float]]] = [[] for _ in range(n_layer)]

    @property
    def length(self) -> int:
        """Number of cached real tokens; also the next decode position."""
        return len(self._keys[0])

    def check_position(self, start_pos: int) -> None:
        """Reject a stale or advanced position: it must match the cached length."""
        if start_pos != self.length:
            raise ValueError(f"start_pos {start_pos} != cached length {self.length}")

    def extend(self, layer: int, keys: Rows, values: Rows) -> tuple[Rows, Rows]:
        """Append this step's rows and return the full ordered context for the layer."""
        if not 0 <= layer < self.n_layer:
            raise IndexError(f"layer {layer} out of range for {self.n_layer} layers")
        rows = len(keys)
        if rows == 0 or rows != len(values):
            raise ValueError("keys and values must be non-empty and of equal length")
        if any(len(k) != self.kv_dim or len(v) != self.kv_dim for k, v in zip(keys, values)):
            raise ValueError(f"K/V rows must have width {self.kv_dim}")
        if len(self._keys[layer]) + rows > self.max_context:
            raise ValueError("context overflow")
        self._keys[layer].extend(keys)
        self._values[layer].extend(values)
        return self._keys[layer], self._values[layer]