"""The deliberately narrow model protocol."""
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelRequest:
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ModelEvent:
    kind: str
    text: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    # Providers may emit a structured output candidate; validation/retry is
    # intentionally kept at the loop boundary rather than in adapters.
    output: Any = None

class Model(Protocol):
    def complete(self, request: ModelRequest) -> AsyncIterator[ModelEvent]: ...
