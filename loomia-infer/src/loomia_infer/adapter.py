"""The model boundary. The engine never imports a model implementation.

The optional ``LoomiaAdapter`` wraps the additive hook
``GPT.forward(idx, prefix=None, cache=None, start_pos=0)`` and translates tensors to
plain rows. The core remains usable without Torch; ``tests/toy_model.py`` provides
an independent deterministic adapter for stdlib-only tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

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


@dataclass(frozen=True)
class ModelIdentity:
    """Non-secret identity for a locally loaded model adapter."""

    kind: str
    name: str
    model: str | None = None

    def to_dict(self) -> dict[str, str]:
        result = {"kind": self.kind, "name": self.name}
        if self.model is not None:
            result["model"] = self.model
        return result


class LoomiaAdapter:
    """Adapt an installed loomia ``GPT`` to the stdlib Infer contract.

    Torch and loomia are imported only when this boundary is instantiated or a
    checkpoint is loaded. Infer's engine and cache remain tensor-library-free:
    the adapter keeps loomia's tensor cache as a private sidecar and mirrors the
    newly computed real-token rows into the public :class:`KVCache`.
    """

    def __init__(
        self,
        model: Any,
        *,
        name: str = "loomia-local",
        model_name: str | None = None,
    ) -> None:
        try:
            import torch
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment.
            raise ImportError("LoomiaAdapter requires the optional loomia/Torch dependency") from exc
        self._torch = torch
        self.model = model
        self._validate_model(model)
        self.model.eval()
        cfg = model.cfg
        self.vocab_size = int(cfg.vocab_size)
        self.n_layer = int(cfg.n_layer)
        self.kv_dim = int(cfg.n_head) * int(cfg.head_dim)
        self.max_context = int(cfg.ctx_len)
        if self.vocab_size <= 0 or self.n_layer <= 0 or self.kv_dim <= 0 or self.max_context <= 0:
            raise ValueError("loomia model geometry must be positive")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        if model_name is not None and not isinstance(model_name, str):
            raise ValueError("model_name must be a string")
        self.identity = ModelIdentity(kind="loomia", name=name, model=model_name)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        model_name: str | None = None,
        map_location: str = "cpu",
    ) -> LoomiaAdapter:
        """Load a versioned loomia checkpoint without duplicating model code."""
        try:
            from loomia import load
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment.
            raise ImportError("LoomiaAdapter.from_checkpoint requires the loomia package") from exc
        checkpoint = Path(path)
        adapter_name = name or checkpoint.stem
        return cls(
            load(str(checkpoint), map_location=map_location),
            name=adapter_name,
            model_name=model_name or adapter_name,
        )

    def new_cache(self) -> KVCache:
        cache = KVCache(self.n_layer, self.kv_dim, self.max_context)
        cache._loomia_adapter = self
        cache._loomia_tensor_cache = [None] * self.n_layer
        return cache

    def forward(
        self,
        tokens: Sequence[int],
        *,
        cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> list[list[float]]:
        """Run loomia and mirror each newly produced K/V row into ``cache``."""
        if not isinstance(start_pos, int) or isinstance(start_pos, bool) or start_pos < 0:
            raise ValueError("start_pos must be a non-negative integer")
        try:
            token_ids = list(tokens)
        except TypeError as exc:
            raise TypeError("tokens must be a sequence of integer token ids") from exc
        if any(isinstance(token, bool) or not isinstance(token, int) for token in token_ids):
            raise TypeError("tokens must be a sequence of integer token ids")
        if any(token < 0 or token >= self.vocab_size for token in token_ids):
            raise ValueError("tokens contain an id outside the vocabulary")
        if start_pos + len(token_ids) > self.max_context:
            raise ValueError("context overflow")
        if cache is not None:
            self._check_cache(cache, start_pos)
        elif start_pos != 0:
            raise ValueError("start_pos requires a cache")

        device = next(self.model.parameters()).device
        idx = self._torch.tensor([token_ids], dtype=self._torch.long, device=device)
        tensor_cache = None if cache is None else cache._loomia_tensor_cache
        with self._torch.no_grad():
            logits = self.model(idx, cache=tensor_cache, start_pos=start_pos)
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != len(token_ids):
            raise ValueError("loomia model returned logits with an incompatible shape")
        if logits.shape[2] != self.vocab_size:
            raise ValueError("loomia model returned logits with an incompatible vocabulary size")
        if cache is not None and token_ids:
            self._mirror_cache(cache, tensor_cache, start_pos, len(token_ids))
        return logits[0].detach().cpu().tolist()

    def _check_cache(self, cache: KVCache, start_pos: int) -> None:
        if not isinstance(cache, KVCache):
            raise TypeError("cache must be a loomia-infer KVCache")
        if getattr(cache, "_loomia_adapter", None) is not self:
            raise ValueError("cache was not created by this adapter")
        if cache.n_layer != self.n_layer or cache.kv_dim != self.kv_dim:
            raise ValueError("cache geometry does not match this adapter")
        cache.check_position(start_pos)
        if any(len(rows) != start_pos for rows in (*cache._keys, *cache._values)):
            raise ValueError("cache layer lengths do not match start_pos")
        tensor_cache = getattr(cache, "_loomia_tensor_cache", None)
        if not isinstance(tensor_cache, list) or len(tensor_cache) != self.n_layer:
            raise ValueError("cache has invalid loomia tensor state")
        for layer, entry in enumerate(tensor_cache):
            if entry is None:
                if start_pos != 0:
                    raise ValueError(f"cache tensor entry {layer} is missing")
                continue
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError(f"cache tensor entry {layer} is invalid")
            key, value = entry
            expected = (1, self.model.cfg.n_head, start_pos, self.model.cfg.head_dim)
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError(f"cache tensor entry {layer} has an invalid shape")

    def _mirror_cache(self, cache: KVCache, tensor_cache: list, start_pos: int, length: int) -> None:
        for layer, entry in enumerate(tensor_cache):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError(f"loomia did not return a cache entry for layer {layer}")
            key, value = entry
            expected = (1, self.model.cfg.n_head, start_pos + length, self.model.cfg.head_dim)
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError(f"loomia cache entry {layer} has an invalid shape")
            keys = key[0, :, start_pos:, :].transpose(0, 1).reshape(length, self.kv_dim)
            values = value[0, :, start_pos:, :].transpose(0, 1).reshape(length, self.kv_dim)
            cache.extend(layer, keys.detach().cpu().tolist(), values.detach().cpu().tolist())

    @staticmethod
    def _validate_model(model: Any) -> None:
        cfg = getattr(model, "cfg", None)
        required = ("vocab_size", "n_layer", "n_head", "head_dim", "ctx_len")
        if cfg is None or any(not hasattr(cfg, field) for field in required):
            raise TypeError("model must expose a loomia cfg with model geometry")
        if not callable(getattr(model, "forward", None)):
            raise TypeError("model must expose forward")
        if not callable(getattr(model, "parameters", None)):
            raise TypeError("model must expose parameters")