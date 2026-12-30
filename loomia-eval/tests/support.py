"""Deterministic adapter fixture kept separate from real checkpoint claims."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loomia_eval.adapters import AdapterIdentity


@dataclass
class FixtureAdapter:
    """Tiny in-memory adapter for mechanism/scorer tests only."""

    name: str = "deterministic-fixture"

    def __post_init__(self):
        self.identity = AdapterIdentity(kind="fixture", name=self.name, model="fixture-v1")
        self.capabilities = frozenset({"token_logprobs", "choice_loglikelihood", "generation"})

    def token_logprobs(self, tokens: Sequence[int]) -> list[float]:
        if tuple(tokens) == (1, 2, 3):
            return [-0.1, -0.2, -0.3]
        return [-0.5] * len(tokens)

    def choice_loglikelihood(self, context: str, choice: str) -> float:
        scores = {("2+2=", "3"): -2.0, ("2+2=", "4"): -0.1}
        return scores.get((context, choice), -1.0)

    def generate(self, prompt: str, *, max_tokens: int, seed: int | None = None) -> str:
        return {"hello": "say hello world", "empty": ""}.get(prompt, "fixture output")[:max_tokens]


@dataclass
class UnsupportedFixture:
    """Adapter exposing generation only, for fail-closed capability tests."""

    def __post_init__(self):
        self.identity = AdapterIdentity(kind="fixture", name="generation-only", model="fixture-v1")
        self.capabilities = frozenset({"generation"})

    def generate(self, prompt: str, *, max_tokens: int, seed: int | None = None) -> str:
        return "output"
