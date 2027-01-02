"""Deterministic workflow budget reservation and settlement ledger."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BudgetLedger:
    limits: dict[str, float | int | None] = field(default_factory=dict)
    used: dict[str, float | int] = field(default_factory=dict)
    reserved: dict[str, float | int] = field(default_factory=dict)

    def __init__(self, budget: Any = None):
        self.limits = {}
        if budget is not None:
            for src, dst in (("max_steps", "steps"), ("max_tokens", "tokens"), ("max_cost_usd", "cost"), ("max_wall_s", "wall_s")):
                value = getattr(budget, src, None)
                if value is not None: self.limits[dst] = value
            self.limits["per_tool"] = getattr(budget, "per_tool", {})
        self.used, self.reserved = {}, {}

    def reserve(self, amount: dict[str, float | int], key: str = "") -> str:
        for name, value in amount.items():
            limit = self.limits.get(name)
            if limit is not None and not isinstance(limit, dict) and self.used.get(name, 0) + self.reserved.get(name, 0) + value > limit:
                raise BudgetExceeded(name)
        for name, value in amount.items(): self.reserved[name] = self.reserved.get(name, 0) + value
        return key

    def settle(self, amount: dict[str, float | int], key: str = "", *, check_reserved: bool = True) -> None:
        # Validate every resource before mutating so an overrun is atomic.
        for name, value in amount.items():
            limit = self.limits.get(name)
            if limit is not None and not isinstance(limit, dict) and self.used.get(name, 0) + value > limit:
                raise BudgetExceeded(name)
            # A child roll-up is the child's aggregate usage, authorized by its
            # envelope (declared) or unbounded (unset); it is bounded by the hard
            # limit above, not by the parent activation's single-step reservation.
            if check_reserved:
                reserved = self.reserved.get(name, 0)
                if reserved and value > reserved:
                    raise BudgetExceeded(name)
        for name, value in amount.items():
            remaining = max(0, self.reserved.get(name, 0) - value)
            if remaining:
                self.reserved[name] = remaining
            else:
                self.reserved.pop(name, None)
            self.used[name] = self.used.get(name, 0) + value

    def release(self, amount: dict[str, float | int], key: str = "") -> None:
        """Return an in-flight reservation after a crash/cancellation."""
        for name, value in amount.items():
            remaining = max(0, self.reserved.get(name, 0) - value)
            if remaining:
                self.reserved[name] = remaining
            else:
                self.reserved.pop(name, None)

    def allocate(self, amount: dict[str, float | int], key: str = "") -> BudgetLedger:
        """Reserve a child envelope from this ledger and return an isolated child."""
        self.reserve(amount, key)
        child = BudgetLedger()
        child.limits = dict(amount)
        child.used, child.reserved = {}, {}
        return child

    def settle_child(self, child: BudgetLedger, key: str = "") -> None:
        """Roll actual child usage into this ledger; unused reservation is returned."""
        for name, limit in child.limits.items():
            actual = child.used.get(name, 0)
            self.settle({name: actual}, key)
            # settle() above accounts actual usage; any unused parent reservation is released.
            unused = max(0, (limit or 0) - actual)
            if unused:
                self.reserved[name] = max(0, self.reserved.get(name, 0) - unused)
            if self.reserved.get(name) == 0:
                self.reserved.pop(name, None)

    def snapshot(self) -> dict[str, Any]:
        return {"limits": self.limits, "used": self.used, "reserved": self.reserved}

    @classmethod
    def restore(cls, data: dict[str, Any]) -> BudgetLedger:
        obj = cls(); obj.limits, obj.used, obj.reserved = data["limits"], data["used"], data["reserved"]; return obj

class BudgetExceeded(RuntimeError):
    def __init__(self, resource: str):
        self.resource = resource
        super().__init__(f"budget exceeded: {resource}")
