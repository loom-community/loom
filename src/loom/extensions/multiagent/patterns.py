"""Governed multi-agent orchestration patterns.

Four explicit team shapes, all over the same governed ``AgentLoop``:

- ``supervisor_team``: a coordinator delegates via ``delegate_<worker>`` tools
  (agents-as-tools / orchestrator-workers).
- ``handoff_team``: peer agents transfer control via ``transfer_to_<peer>``
  routing calls intercepted at the model boundary (swarm-style handoffs).
- ``pipeline_team``: fixed sequential stages, each feeding the next.
- ``parallel_team``: concurrent fan-out with a reducer/judge fan-in.

All patterns share one append-only team journal and one hard-budget ledger;
worker usage is reconciled exactly once.  Workers are read-only; only the
supervisor pattern can opt into write delegation, gated by normal approval.
"""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from loom.core.budget import Budget
from loom.core.loop import (
    AgentLoop,
    CoreJournal,
    DeferredRecoveryRequests,
    DeferredToolRequests,
)
from loom.core.model import ModelEvent
from loom.core.policy import Policy, PolicyMode
from loom.core.registry import ToolRegistry
from loom.core.tools import Tool
from loom.core.types import StopReason

from .team import AgentSpec, Team, TeamResult, _reconcile, _run_worker, _worker_prepare


def _unique_specs(workers: list[AgentSpec]) -> dict[str, AgentSpec]:
    if not workers:
        raise ValueError("team requires at least one worker")
    specs: dict[str, AgentSpec] = {}
    for spec in workers:
        if spec.name in specs:
            raise ValueError(f"duplicate worker name: {spec.name}")
        specs[spec.name] = spec
    return specs


def _mode(policy: Policy | PolicyMode) -> PolicyMode:
    return policy.mode if isinstance(policy, Policy) else PolicyMode(policy)


def _failed(outcome) -> StopReason:
    return outcome.stop_reason or StopReason(code="worker_failed", message=outcome.error or "worker failed")


class SupervisorTeam(Team):
    """LLM-driven delegation: the supervisor calls workers as constrained tools."""

    mode = "supervisor"

    def __init__(self, supervisor: AgentSpec, workers: list[AgentSpec], *,
                 budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                 read_only: bool = True, max_delegations: int | None = None,
                 journal: CoreJournal | None = None):
        super().__init__(budget=budget, journal=journal)
        self.policy_mode = _mode(policy)
        self.read_only = read_only
        self.specs = _unique_specs(workers)
        self.supervisor_name = supervisor.name
        if supervisor.name in self.specs:
            raise ValueError("supervisor name collides with a worker name")
        delegates = [self._delegate_tool(spec, max_delegations) for spec in self.specs.values()]
        names = {item.name for item in supervisor.tools}
        if names & {item.name for item in delegates}:
            raise ValueError("delegate tool name collides with a supervisor tool")
        self.loop = AgentLoop(
            supervisor.model, ToolRegistry([*supervisor.tools, *delegates]),
            policy=Policy(self.policy_mode), ledger=self.ledger, journal=self.journal,
            prepare=_worker_prepare(supervisor.instructions),
        )

    def _delegate_tool(self, spec: AgentSpec, max_delegations: int | None) -> Tool:
        async def delegate(task: str) -> dict[str, Any]:
            outcome = await _run_worker(spec, task, team_ledger=self.ledger,
                                        policy_mode=self.policy_mode, read_only=self.read_only)
            stop = _reconcile(self.ledger, outcome)
            self.workers.append(outcome)
            self.journal.append("delegation", worker=spec.name, status=outcome.status,
                                output=outcome.output, journal_digest=outcome.journal_digest)
            if stop is not None:
                return {"status": "stopped", "output": outcome.output,
                        "stop_reason": stop.model_dump(), "error": stop.message}
            return outcome.as_dict()

        return Tool(
            f"delegate_{spec.name}",
            f"Delegate a task to {spec.name}. {spec.instructions}".strip(),
            delegate, side_effect="read", requires_approval=not self.read_only,
            max_calls=max_delegations,
            schema={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
        )

    async def run(self, task: str) -> TeamResult | DeferredToolRequests | DeferredRecoveryRequests:
        self._start(task, [self.supervisor_name, *self.specs])
        result = await self.loop.run(task)
        if isinstance(result, (DeferredToolRequests, DeferredRecoveryRequests)):
            return result
        return self._finish(result.output, result.stop_reason)

    async def resume(self, pause_token: str, *, approve: bool, reason: str = "") -> TeamResult | DeferredToolRequests | DeferredRecoveryRequests:
        result = await self.loop.resume(pause_token, approve=approve, reason=reason)
        if isinstance(result, (DeferredToolRequests, DeferredRecoveryRequests)):
            return result
        return self._finish(result.output, result.stop_reason)


class _HandoffMiddleware:
    """Intercept transfer routing calls at the model boundary.

    A transfer is a routing signal, not an executed tool: the turn ends and
    the orchestrator switches the active agent (runner-intercepted handoff).
    """

    name = "multiagent_handoff"

    def __init__(self, state: dict[str, Any], transfer_names: set[str]):
        self.state = state
        self.transfer_names = transfer_names

    async def on_model_call(self, context, request, call):
        events = await call(request)
        for event in events:
            if event.kind == "tool_call" and event.tool_name in self.transfer_names:
                target = event.tool_name.removeprefix("transfer_to_")
                self.state["handoff"] = {"to": target, "message": str(event.tool_args.get("message", ""))}
                kept = [item for item in events if item.kind != "tool_call"]
                return [*kept, ModelEvent(kind="text", text=f"[handoff to {target}]")]
        return events


def _handoff_prompt(task: str, transcript: list[tuple[str, str]], message: str) -> str:
    history = "\n".join(f"{name}: {output}" for name, output in transcript)
    return (f"{task}\n\nConversation so far:\n{history}\n\n"
            f"Handoff message: {message}\nContinue the task from here.")


class HandoffTeam(Team):
    """Peer routing: agents transfer control until one answers or bounds hit."""

    mode = "handoff"

    def __init__(self, workers: list[AgentSpec], *, entry: str | None = None,
                 budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                 max_handoffs: int = 8, journal: CoreJournal | None = None):
        super().__init__(budget=budget, journal=journal)
        if max_handoffs < 1:
            raise ValueError("max_handoffs must be >= 1")
        self.specs = _unique_specs(workers)
        self.entry = entry or workers[0].name
        if self.entry not in self.specs:
            raise ValueError(f"unknown entry worker: {self.entry}")
        self.max_handoffs = max_handoffs
        self.policy_mode = _mode(policy)

    def _transfer_tools(self, active: AgentSpec, state: dict[str, Any]) -> tuple[Tool, ...]:
        tools = []
        for peer in self.specs.values():
            if peer.name == active.name:
                continue

            def transfer(message: str = "", _peer: str = peer.name) -> dict[str, Any]:
                state["handoff"] = {"to": _peer, "message": message}
                return {"handoff": _peer}

            tools.append(Tool(
                f"transfer_to_{peer.name}",
                f"Transfer the conversation to {peer.name}. {peer.instructions}".strip(),
                transfer, side_effect="read",
                schema={"type": "object", "properties": {"message": {"type": "string"}}, "required": []},
            ))
        return tuple(tools)

    async def run(self, task: str) -> TeamResult:
        self._start(task, list(self.specs))
        active = self.specs[self.entry]
        prompt = task
        transcript: list[tuple[str, str]] = []
        for hop in range(self.max_handoffs + 1):
            state: dict[str, Any] = {}
            transfers = self._transfer_tools(active, state)
            outcome = await _run_worker(
                active, prompt, team_ledger=self.ledger, policy_mode=self.policy_mode,
                extra_tools=transfers,
                middleware=(_HandoffMiddleware(state, {item.name for item in transfers}),),
            )
            stop = _reconcile(self.ledger, outcome)
            self.workers.append(outcome)
            self.journal.append("handoff_turn", agent=active.name, status=outcome.status,
                                output=outcome.output, journal_digest=outcome.journal_digest)
            if stop is not None or outcome.status != "success":
                return self._finish(outcome.output, stop or _failed(outcome))
            handoff = state.get("handoff")
            if handoff is None:
                return self._finish(outcome.output)
            if hop >= self.max_handoffs:
                return self._finish(outcome.output, StopReason(
                    code="handoffs_exceeded", message=f"handoff budget exhausted ({self.max_handoffs})"))
            transcript.append((active.name, outcome.output))
            self.journal.append("handoff", **{"from": active.name}, to=handoff["to"],
                                message=handoff["message"])
            active = self.specs[handoff["to"]]
            prompt = _handoff_prompt(task, transcript, handoff["message"])
        raise AssertionError("handoff loop terminated unexpectedly")


class PipelineTeam(Team):
    """Fixed sequential stages; each stage receives the previous output."""

    mode = "pipeline"

    def __init__(self, workers: list[AgentSpec], *, budget: Budget | None = None,
                 policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                 journal: CoreJournal | None = None):
        super().__init__(budget=budget, journal=journal)
        self.specs = _unique_specs(workers)
        self.policy_mode = _mode(policy)

    async def run(self, task: str) -> TeamResult:
        self._start(task, list(self.specs))
        prompt = task
        previous = None
        for spec in self.specs.values():
            if previous is not None:
                prompt = f"{task}\n\nOutput from {previous.name}:\n{previous.output}"
            outcome = await _run_worker(spec, prompt, team_ledger=self.ledger,
                                        policy_mode=self.policy_mode)
            stop = _reconcile(self.ledger, outcome)
            self.workers.append(outcome)
            self.journal.append("stage_result", stage=spec.name, status=outcome.status,
                                output=outcome.output, journal_digest=outcome.journal_digest)
            if stop is not None or outcome.status != "success":
                return self._finish(outcome.output, stop or _failed(outcome))
            previous = outcome
        return self._finish(previous.output if previous else "")


def _judge_prompt(task: str, outcomes: list) -> str:
    views = "\n\n".join(f"{item.name}: {item.output}" for item in outcomes)
    return f"{task}\n\nWorker outputs:\n{views}\n\nSynthesize the final answer."


class ParallelTeam(Team):
    """Concurrent fan-out to workers, then a deterministic fan-in aggregate."""

    mode = "parallel"

    def __init__(self, workers: list[AgentSpec], *, aggregator: AgentSpec | Callable | None = None,
                 budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                 journal: CoreJournal | None = None):
        super().__init__(budget=budget, journal=journal)
        self.specs = _unique_specs(workers)
        if isinstance(aggregator, AgentSpec) and aggregator.name in self.specs:
            raise ValueError("aggregator name collides with a worker name")
        self.aggregator = aggregator
        self.policy_mode = _mode(policy)

    async def run(self, task: str) -> TeamResult:
        self._start(task, list(self.specs))
        outcomes = await asyncio.gather(*[
            _run_worker(spec, task, team_ledger=self.ledger, policy_mode=self.policy_mode)
            for spec in self.specs.values()
        ])
        stop = None
        for outcome in outcomes:
            self.workers.append(outcome)
            self.journal.append("worker_result", worker=outcome.name, status=outcome.status,
                                output=outcome.output, journal_digest=outcome.journal_digest)
            if stop is None:
                stop = _reconcile(self.ledger, outcome)
        failed = next((item for item in outcomes if item.status != "success"), None)
        if stop is not None or failed is not None:
            joined = "\n\n".join(item.output for item in outcomes if item.output)
            return self._finish(joined, stop or _failed(failed))
        if isinstance(self.aggregator, AgentSpec):
            judge = await _run_worker(self.aggregator, _judge_prompt(task, outcomes),
                                      team_ledger=self.ledger, policy_mode=self.policy_mode)
            judge_stop = _reconcile(self.ledger, judge)
            self.workers.append(judge)
            self.journal.append("aggregate", worker=judge.name, status=judge.status,
                                output=judge.output, journal_digest=judge.journal_digest)
            if judge_stop is not None or judge.status != "success":
                return self._finish(judge.output, judge_stop or _failed(judge))
            output = judge.output
        elif self.aggregator is not None:
            value = self.aggregator(task, [item.output for item in outcomes])
            output = await value if inspect.isawaitable(value) else value
            self.journal.append("aggregate", output=output)
        else:
            output = "\n\n".join(f"{item.name}: {item.output}" for item in outcomes)
            self.journal.append("aggregate", output=output)
        return self._finish(output)


def supervisor_team(*, supervisor: AgentSpec, workers: list[AgentSpec],
                    budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                    read_only: bool = True, max_delegations: int | None = None,
                    journal: CoreJournal | None = None) -> SupervisorTeam:
    """Build an orchestrator-workers team (agents-as-tools delegation)."""
    return SupervisorTeam(supervisor, workers, budget=budget, policy=policy,
                          read_only=read_only, max_delegations=max_delegations, journal=journal)


def handoff_team(*, workers: list[AgentSpec], entry: str | None = None,
                 budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                 max_handoffs: int = 8, journal: CoreJournal | None = None) -> HandoffTeam:
    """Build a swarm-style team with runner-intercepted peer handoffs."""
    return HandoffTeam(workers, entry=entry, budget=budget, policy=policy,
                       max_handoffs=max_handoffs, journal=journal)


def pipeline_team(*, workers: list[AgentSpec], budget: Budget | None = None,
                  policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                  journal: CoreJournal | None = None) -> PipelineTeam:
    """Build a sequential multi-agent pipeline (stage output feeds the next)."""
    return PipelineTeam(workers, budget=budget, policy=policy, journal=journal)


def parallel_team(*, workers: list[AgentSpec], aggregator: AgentSpec | Callable | None = None,
                  budget: Budget | None = None, policy: Policy | PolicyMode = PolicyMode.DEFAULT,
                  journal: CoreJournal | None = None) -> ParallelTeam:
    """Build a concurrent fan-out team with a reducer callable or judge agent."""
    return ParallelTeam(workers, aggregator=aggregator, budget=budget, policy=policy, journal=journal)


__all__ = ["HandoffTeam", "ParallelTeam", "PipelineTeam", "SupervisorTeam",
           "handoff_team", "parallel_team", "pipeline_team", "supervisor_team"]
