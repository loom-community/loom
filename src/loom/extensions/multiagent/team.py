"""Shared team types and governed worker execution for multi-agent patterns.

Every worker invocation gets a fresh loop, context, and journal (isolation),
while its completed usage is reconciled into one team ledger exactly once
(hard shared budget).  Workers are read-only by default; write delegation is
an explicit opt-in gated by the normal approval contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loom.core.agent import min_non_none, remaining
from loom.core.budget import Budget, UsageLedger
from loom.core.errors import BudgetExceeded
from loom.core.loop import (
    AgentLoop,
    CoreJournal,
    DeferredRecoveryRequests,
    DeferredToolRequests,
    LoopResult,
)
from loom.core.middleware import MiddlewareStack
from loom.core.model import Model
from loom.core.policy import Policy, PolicyMode
from loom.core.registry import ToolRegistry
from loom.core.tools import Tool
from loom.core.types import StopReason, Usage


@dataclass(kw_only=True)
class AgentSpec:
    """A named team member: role instructions, model, tools, and optional cap."""

    name: str
    model: Model
    instructions: str = ""
    tools: tuple[Tool, ...] = ()
    budget: Budget | None = None


@dataclass
class WorkerOutcome:
    name: str
    status: str
    output: str
    usage: Usage
    stop_reason: StopReason | None
    journal_digest: str
    error: str | None
    ledger: UsageLedger = field(repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "output": self.output,
            "usage": self.usage.model_dump(),
            "stop_reason": self.stop_reason.model_dump() if self.stop_reason else None,
            "journal_digest": self.journal_digest,
            "error": self.error,
        }


@dataclass
class TeamResult:
    mode: str
    output: str
    usage: Usage
    stop_reason: StopReason | None
    workers: list[dict[str, Any]]


def _worker_prepare(instructions: str):
    def prepare(messages, schemas, *, terminal):
        if terminal or not instructions:
            return None
        return [{"role": "system", "content": instructions}, *messages], schemas

    return prepare


def _child_budget(spec_budget: Budget | None, team_ledger: UsageLedger) -> Budget:
    source = spec_budget or Budget(steps=20)
    used = team_ledger.usage
    steps = min_non_none(source.steps, remaining(team_ledger.budget.steps, team_ledger.steps))
    tokens = min_non_none(source.tokens, remaining(team_ledger.budget.tokens, used.input_tokens + used.output_tokens))
    return Budget(
        steps=None if steps is None else int(steps),
        tokens=None if tokens is None else int(tokens),
        cost=min_non_none(source.cost, remaining(team_ledger.budget.cost, used.cost)),
        wall_s=source.wall_s,
        per_tool=source.per_tool,
        per_tool_wall_s=source.per_tool_wall_s,
        total_tool_calls=source.total_tool_calls,
    )


async def _run_worker(
    spec: AgentSpec,
    task: str,
    *,
    team_ledger: UsageLedger,
    policy_mode: PolicyMode,
    read_only: bool = True,
    extra_tools: tuple[Tool, ...] = (),
    middleware: tuple[Any, ...] = (),
) -> WorkerOutcome:
    """Run one governed worker turn; the caller reconciles usage into the team.

    Mirrors ``Agent.as_tool`` semantics: read-only tool filtering by default,
    budget intersected with the team's remaining allowance, and bounded
    auto-resume of child approval pauses (the delegating call is the gate).
    """
    tools = [item for item in spec.tools if not read_only or item.side_effect == "read"]
    ledger = UsageLedger(_child_budget(spec.budget, team_ledger))
    loop = AgentLoop(
        spec.model,
        ToolRegistry([*tools, *extra_tools]),
        policy=Policy(policy_mode),
        ledger=ledger,
        journal=CoreJournal(),
        middleware=MiddlewareStack(list(middleware)),
        prepare=_worker_prepare(spec.instructions),
    )
    error: Exception | None = None
    result: LoopResult | None = None
    try:
        pending = await loop.run(task)
        resumes = 0
        while isinstance(pending, DeferredToolRequests):
            resumes += 1
            if resumes > 32:
                raise RuntimeError("worker approval loop exceeded")
            pending = await loop.resume(pending.pause_token, approve=True)
        if isinstance(pending, LoopResult):
            result = pending
        else:
            error = RuntimeError("worker did not reach a terminal result")
    except Exception as exc:
        error = exc
    if error is not None or result is None:
        return WorkerOutcome(spec.name, "error", "", ledger.usage, None,
                             loop.journal.digest(), str(error), ledger)
    status = "success" if result.stop_reason is None else "stopped"
    return WorkerOutcome(spec.name, status, result.output, ledger.usage,
                         result.stop_reason, loop.journal.digest(), None, ledger)


def _reconcile(team_ledger: UsageLedger, outcome: WorkerOutcome) -> StopReason | None:
    try:
        team_ledger.reconcile_child(outcome.ledger)
    except BudgetExceeded as exc:
        return exc.stop_reason
    return None


class Team:
    """Base facade: one shared journal and one hard-budget ledger per team."""

    mode = "team"

    def __init__(self, *, budget: Budget | None = None, journal: CoreJournal | None = None):
        self.journal = journal or CoreJournal()
        self.ledger = UsageLedger(budget or Budget())
        self.workers: list[WorkerOutcome] = []

    def _start(self, task: str, names: list[str]) -> None:
        self.journal.append("team_started", mode=self.mode, task=task, workers=names)

    def _finish(self, output: str, stop_reason: StopReason | None = None) -> TeamResult:
        self.journal.append("team_result", mode=self.mode, output=output,
                            stop_reason=stop_reason.model_dump() if stop_reason else None)
        return TeamResult(self.mode, output, self.ledger.usage, stop_reason,
                          [item.as_dict() for item in self.workers])

    async def run(self, task: str) -> TeamResult | DeferredToolRequests | DeferredRecoveryRequests:
        raise NotImplementedError

    async def resume(self, pause_token: str, *, approve: bool, reason: str = "") -> TeamResult | DeferredToolRequests | DeferredRecoveryRequests:
        raise RuntimeError(f"{self.mode} team has no approval pause to resume")


__all__ = ["AgentSpec", "Team", "TeamResult", "WorkerOutcome"]
