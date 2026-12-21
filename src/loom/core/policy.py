"""Three-state policy decisions and monotonic tightening rules."""
from enum import Enum
from typing import Any

from .types import Action, Decision


class PolicyMode(str, Enum):
    DEFAULT = "default"
    EXPLORE = "explore"
    DONT_ASK = "dont_ask"

class Policy:
    def __init__(self, mode: PolicyMode = PolicyMode.DEFAULT):
        self.mode = mode
        self._approved: set[tuple[str, str]] = set()
        self._deny_rules: list[Any] = []

    def add_deny_rule(self, rule) -> None:
        """Add a monotonic rule; rules can only turn an action into denial."""
        self._deny_rules.append(rule)

    @staticmethod
    def _fingerprint(action: Action) -> tuple[str, str]:
        return action.name, repr(sorted(action.args.items()))

    def approve(self, action: Action) -> None:
        """Remember an exact validated tool payload, never a looser pattern."""
        self._approved.add(self._fingerprint(action))

    def is_approved(self, action: Action) -> bool:
        return self._fingerprint(action) in self._approved

    def check(self, action: Action) -> Decision:
        effect = action.args.get("side_effect")
        if any(rule(action) for rule in self._deny_rules):
            return "deny"
        if self.mode is PolicyMode.EXPLORE and action.kind == "tool" and effect not in (None, "read"):
            return "deny"
        if self.mode is PolicyMode.DONT_ASK and action.kind == "tool" and effect not in (None, "read"):
            return "deny"
        if action.kind == "tool" and self._fingerprint(action) in self._approved:
            return "allow"
        if action.kind == "tool" and effect == "external":
            return "require_approval"
        return "allow"
