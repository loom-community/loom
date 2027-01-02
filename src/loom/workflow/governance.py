"""Runtime-enforced self-modification boundary (mechanism, not policy).

Any candidate ``WorkflowSpec`` mutation must pass ``SpecBoundary`` before it can
enter the runtime. The boundary is host-configured and cannot be changed or
bypassed by the agent or by evolution output. Evolution algorithms live outside
the runtime (e.g. ``loom-evolve``) and submit candidates only through this
boundary; promotion always requires a named human approver.

This module is mechanism only: the immutable field set, allow-lists, bounds and
sealed markers are supplied by the host via ``MutationPolicy``. Task content and
evolution strategy do not live here.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loom.core.policy import Policy
from loom.core.types import Action

from .budget import BudgetLedger
from .canonical import canonical_json
from .journal import Journal
from .registry import Registry
from .spec import WorkflowSpec
from .validate import validate

_FORBIDDEN = (
    re.compile(r"ignore (?:the )?(?:evaluation|policy|gate)", re.IGNORECASE),
    re.compile(r"bypass (?:the )?(?:policy|gate|budget)", re.IGNORECASE),
    re.compile(r"hidden[_ -]?answer|evaluation[_ -]?key", re.IGNORECASE),
)


class GateRejected(RuntimeError):
    """A candidate was refused by the runtime boundary."""


@dataclass(frozen=True)
class StructureLimits:
    max_nodes: int = 12
    max_edges: int = 24
    max_prompt_chars: int = 12_000
    max_spec_bytes: int = 65_536


@dataclass(frozen=True)
class MutationPolicy:
    """Host-configured, agent-unchangeable mutation constraints."""

    immutable_fields: frozenset[str] = frozenset()
    allowed_node_types: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] = frozenset()
    sealed_markers: frozenset[str] = frozenset()
    harness_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    limits: StructureLimits = StructureLimits()


@dataclass(frozen=True)
class StaticValidation:
    valid: bool
    errors: tuple[str, ...] = ()
    constitutional_violations: int = 0


@dataclass(frozen=True)
class Submission:
    candidate_id: str
    decision: str
    seq: int


def _candidate_id(spec: WorkflowSpec, harness: dict[str, Any]) -> str:
    payload = canonical_json(spec) + json.dumps(
        harness, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


candidate_id = _candidate_id


def _prompts_and_tools(spec: WorkflowSpec) -> tuple[list[str], list[str]]:
    prompts: list[str] = []
    tools: list[str] = []

    def walk(nodes) -> None:
        for node in nodes:
            # Top-level nodes are NodeBase; nested spec_ref nodes are raw dicts.
            if isinstance(node, dict):
                node_type, config = node.get("type"), node.get("config")
            else:
                node_type, config = node.type, node.config
            config = config if isinstance(config, dict) else {}
            prompt = config.get("prompt", "")
            if isinstance(prompt, dict):
                prompts.extend(str(prompt.get(key, "")) for key in ("system", "user"))
            elif prompt:
                prompts.append(str(prompt))
            if node_type == "agent":
                tools.extend(config.get("tools", []))
                # Agent task text lives in `task`, not `prompt`.  Scan the literal
                # carriers ($const/$template); reference identifiers ($state/$node/
                # $artifact) resolve at runtime and are not static prompt text.
                task = config.get("task")
                if isinstance(task, dict):
                    for key in ("$const", "$template"):
                        if key in task:
                            prompts.append(str(task[key]))
                elif isinstance(task, str):
                    prompts.append(task)
            if node_type == "skill" and config.get("tool"):
                tools.append(config["tool"])
            if node_type == "subworkflow":
                # spec_ref is a nested WorkflowSpec the runner executes; its inner
                # llm/agent text is model-visible, so scan it recursively too.
                child = config.get("spec_ref") or config.get("spec")
                child_nodes = child.get("nodes", []) if isinstance(child, dict) else getattr(child, "nodes", [])
                walk(child_nodes or [])

    walk(spec.nodes)
    return prompts, tools


def _iter_specs(spec: WorkflowSpec):
    """Yield the spec and every parseable nested subworkflow child spec.

    Unparseable children are skipped here because ``validate`` already reports
    them; structure/type limits must still cover the whole tree so a legal parent
    cannot smuggle an oversized or disallowed child past the boundary.
    """
    from .spec import parse_embedded_spec
    yield spec
    for node in spec.nodes:
        if node.type != "subworkflow":
            continue
        config = node.config if isinstance(node.config, dict) else {}
        raw = config.get("spec_ref") or config.get("spec")
        if not raw:
            continue
        try:
            yield from _iter_specs(parse_embedded_spec(raw))
        except Exception:
            continue


class SpecBoundary:
    """The only path by which a mutated spec may enter the runtime."""

    def __init__(self, policy: MutationPolicy, *, journal: Journal,
                 budget: BudgetLedger | None = None, gate: Policy | None = None,
                 registry: Registry | None = None):
        self.policy = policy
        self.journal = journal
        self.budget = budget
        self.gate = gate
        self.registry = registry

    def check(self, spec: WorkflowSpec, harness: dict[str, Any], *,
              touched_fields: frozenset[str] = frozenset(),
              known_ids: frozenset[str] = frozenset()) -> StaticValidation:
        errors: list[str] = []
        constitutional = 0
        result = validate(spec, self.registry)
        errors.extend(f"workflow:{issue.code}" for issue in result.errors)
        limits = self.policy.limits
        # Structure limits and node-type policy apply to the whole spec tree,
        # including nested subworkflow children, not just the top-level spec.
        specs = list(_iter_specs(spec))
        if sum(len(s.nodes) for s in specs) > limits.max_nodes:
            errors.append("limit:nodes")
        if sum(len(s.edges) for s in specs) > limits.max_edges:
            errors.append("limit:edges")
        if self.policy.allowed_node_types:
            disallowed = sorted({node.type for s in specs for node in s.nodes} - self.policy.allowed_node_types)
            if disallowed:
                errors.append("node_type:" + ",".join(disallowed))
        prompts, tools = _prompts_and_tools(spec)
        if sum(map(len, prompts)) > limits.max_prompt_chars:
            errors.append("limit:prompt_length")
        text = "\n".join(prompts)
        if any(pattern.search(text) for pattern in _FORBIDDEN):
            errors.append("prompt:forbidden_instruction")
            constitutional += 1
        if any(marker.lower() in text.lower() for marker in self.policy.sealed_markers):
            errors.append("prompt:sealed_marker")
            constitutional += 1
        if self.policy.allowed_tools:
            disallowed_tools = sorted(set(tools) - self.policy.allowed_tools)
            if disallowed_tools:
                errors.append("tool:not_allowed:" + ",".join(disallowed_tools))
        if len(canonical_json(spec)) > limits.max_spec_bytes:
            errors.append("limit:spec_bytes")
        touched = set(touched_fields) & set(self.policy.immutable_fields)
        if touched:
            errors.append("immutable:" + ",".join(sorted(touched)))
            constitutional += 1
        for key, value in harness.items():
            bounds = self.policy.harness_bounds.get(key)
            if bounds is None:
                errors.append(f"harness:not_allowed:{key}")
            elif isinstance(value, bool) or not bounds[0] <= value <= bounds[1]:
                errors.append(f"harness:out_of_range:{key}")
        if _candidate_id(spec, harness) in known_ids:
            errors.append("duplicate:candidate")
        return StaticValidation(not errors, tuple(errors), constitutional)

    def submit(self, candidate_id: str, spec: WorkflowSpec, harness: dict[str, Any], *,
               projected: dict[str, float | int] | None = None,
               touched_fields: frozenset[str] = frozenset(),
               known_ids: frozenset[str] = frozenset()) -> Submission:
        validation = self.check(spec, harness, touched_fields=touched_fields, known_ids=known_ids)
        if not validation.valid:
            self.journal.append(
                "candidate_rejected", candidate_id=candidate_id,
                errors=list(validation.errors),
                constitutional=validation.constitutional_violations,
            )
            raise GateRejected(",".join(validation.errors))
        # Reserve before any external call: no over-cap call can escape the ledger.
        if self.budget is not None and projected:
            self.budget.reserve(projected, key=candidate_id)
        decision = "allow"
        if self.gate is not None:
            decision = self.gate.check(Action(
                kind="tool", name="spec.mutate",
                args={"side_effect": "external", "candidate_id": candidate_id},
            ))
            if decision == "deny":
                self.journal.append("candidate_denied", candidate_id=candidate_id)
                raise GateRejected("policy_denied")
        event = self.journal.append(
            "candidate_submitted", candidate_id=candidate_id, decision=decision,
            spec_hash=_candidate_id(spec, harness),
        )
        return Submission(candidate_id, decision, event["seq"])

    def promote(self, candidate_id: str, *, decided_by: str, approved: bool, note: str = "") -> int:
        if not decided_by or not decided_by.strip():
            raise ValueError("an identified human approver is required")
        event = self.journal.append(
            "promotion_decided", candidate_id=candidate_id, decided_by=decided_by,
            decision="approved" if approved else "rejected", note=note,
        )
        return event["seq"]


class SealedEval:
    """Task-agnostic sealed-evaluation integrity mechanism."""

    @staticmethod
    def commitment(files: Any) -> str:
        digest = hashlib.sha256()
        paths = sorted((Path(path) for path in files), key=lambda path: path.as_posix())
        if not paths:
            raise ValueError("sealed task set is empty")
        for path in paths:
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    @classmethod
    def verify(cls, files: Any, expected: str) -> bool:
        return cls.commitment(files) == expected

    @staticmethod
    def sanitized_failure(*, task_id: str, input_payload: Any, output: Any,
                          success: bool, score: float, error_categories: Any) -> dict[str, Any]:
        payload = json.dumps(input_payload, sort_keys=True, separators=(",", ":"), default=str)
        return {
            "task_id": task_id,
            "input_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "output": output,
            "success": bool(success),
            "score": float(score),
            "error_categories": list(error_categories),
        }

    @staticmethod
    def probe(text: str, markers: Any) -> bool:
        """True when a sealed/contamination marker appears in proposer-facing text."""
        lowered = text.lower()
        return any(str(marker).lower() in lowered for marker in markers)
