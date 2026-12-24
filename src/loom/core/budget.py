"""Hard, caller-declared execution limits and usage ledger."""
from dataclasses import dataclass
from time import monotonic

from .types import StopReason, Usage


@dataclass
class Budget:
    steps: int | None = None
    tokens: int | None = None
    cost: float | None = None
    wall_s: float | None = None
    per_tool: int | None = None
    per_tool_wall_s: float | None = None
    presets: dict[str, "Budget"] | None = None
    total_tool_calls: int | None = None

    @classmethod
    def preset(cls, name: str) -> "Budget":
        presets = {"tiny": cls(steps=5, tokens=2_000, wall_s=30),
                   "standard": cls(steps=20, tokens=20_000, wall_s=300)}
        try:
            return presets[name]
        except KeyError:
            raise ValueError(f"unknown budget preset: {name}") from None

class UsageLedger:
    def __init__(self, budget: Budget):
        self.budget, self.usage, self.steps = budget, Usage(), 0
        self.started = monotonic()
        self.tool_calls: dict[str, int] = {}
        self.tool_started: dict[str, float] = {}
        self.total_tool_calls = 0

    def finish_tool(self, tool_name: str) -> None:
        # The caller wraps the awaitable in asyncio.wait_for.  This method is
        # intentionally bookkeeping-only: a completed tool must never be
        # mistaken for a hard timeout discovered after its side effects.
        self.tool_started.pop(tool_name, None)
    def reserve_step(self, tool_name: str | None = None, max_calls: int | None = None) -> None:
        # Check before consuming the reservation: a rejected call never becomes
        # an extra unit of usage, while the call already in flight may be one
        # unit over a token/cost budget and is settled after it returns.
        if self.budget.steps is not None and self.steps >= self.budget.steps:
            from .errors import BudgetExceeded
            raise BudgetExceeded(StopReason(code="steps_exceeded", message="step budget exceeded"))
        # Effective per-tool cap is the tighter of the caller budget
        # (Budget.per_tool) and the tool contract (Tool.max_calls).
        caps = [c for c in (self.budget.per_tool, max_calls) if c is not None]
        if tool_name and caps and self.tool_calls.get(tool_name, 0) >= min(caps):
            from .errors import BudgetExceeded
            raise BudgetExceeded(StopReason(code="tool_calls_exceeded", message=f"tool budget exceeded: {tool_name}"))
        if tool_name and self.budget.total_tool_calls is not None and self.total_tool_calls >= self.budget.total_tool_calls:
            from .errors import BudgetExceeded
            raise BudgetExceeded(StopReason(code="total_tool_calls_exceeded", message="total tool-call budget exceeded"))
        self.steps += 1
        if tool_name:
            self.tool_calls[tool_name] = self.tool_calls.get(tool_name, 0) + 1
            self.total_tool_calls += 1
        reason = self.reason(tool_name)
        if reason:
            from .errors import BudgetExceeded
            raise BudgetExceeded(reason)
    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        self.usage.input_tokens += input_tokens; self.usage.output_tokens += output_tokens
        reason = self.reason()
        if reason:
            from .errors import BudgetExceeded
            raise BudgetExceeded(reason)

    def reconcile_child(self, child: "UsageLedger") -> None:
        """Charge completed child usage to this ledger exactly once.

        Atomic: every projected dimension is validated before any field is
        mutated, so a rejected reconcile leaves this ledger untouched and
        the raised stop_reason names the dimension that actually overflowed.
        """
        from .errors import BudgetExceeded
        projected_steps = self.steps + child.steps
        projected_input = self.usage.input_tokens + child.usage.input_tokens
        projected_output = self.usage.output_tokens + child.usage.output_tokens
        projected_cost = self.usage.cost + child.usage.cost
        projected_tool_calls = self.total_tool_calls + child.total_tool_calls
        if self.budget.steps is not None and projected_steps > self.budget.steps:
            raise BudgetExceeded(StopReason(code="steps_exceeded", message="child step budget exceeded"))
        if self.budget.tokens is not None and projected_input + projected_output > self.budget.tokens:
            raise BudgetExceeded(StopReason(code="tokens_exceeded", message="child token budget exceeded"))
        if self.budget.cost is not None and projected_cost > self.budget.cost:
            raise BudgetExceeded(StopReason(code="cost_exceeded", message="child cost budget exceeded"))
        if self.budget.wall_s is not None and monotonic() - self.started > self.budget.wall_s:
            raise BudgetExceeded(StopReason(code="wall_time_exceeded", message="wall-time budget exceeded"))
        if self.budget.total_tool_calls is not None and projected_tool_calls > self.budget.total_tool_calls:
            raise BudgetExceeded(StopReason(code="total_tool_calls_exceeded", message="child total tool-call budget exceeded"))
        self.steps = projected_steps
        self.usage.input_tokens = projected_input
        self.usage.output_tokens = projected_output
        self.usage.cost = projected_cost
        self.total_tool_calls = projected_tool_calls
    def reason(self, tool_name: str | None = None) -> StopReason | None:
        b = self.budget
        if b.steps is not None and self.steps > b.steps: return StopReason(code="steps_exceeded", message="step budget exceeded")
        if b.tokens is not None and self.usage.input_tokens + self.usage.output_tokens > b.tokens: return StopReason(code="tokens_exceeded", message="token budget exceeded")
        if b.cost is not None and self.usage.cost > b.cost: return StopReason(code="cost_exceeded", message="cost budget exceeded")
        if b.wall_s is not None and monotonic() - self.started > b.wall_s: return StopReason(code="wall_time_exceeded", message="wall-time budget exceeded")
        if tool_name and b.per_tool is not None and self.tool_calls.get(tool_name, 0) > b.per_tool: return StopReason(code="tool_calls_exceeded", message=f"tool budget exceeded: {tool_name}")
        if b.total_tool_calls is not None and self.total_tool_calls > b.total_tool_calls: return StopReason(code="total_tool_calls_exceeded", message="total tool-call budget exceeded")
        return None
