"""Governed, explicit agent-paradigm presets.

The presets in this module are thin orchestration layers over the same
``AgentLoop`` used by the regular harness presets.  They deliberately share a
journal and usage ledger across all stages of a run.
"""
from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from loom.core.budget import Budget, UsageLedger
from loom.core.loop import (
    AgentLoop,
    CoreJournal,
    DeferredRecoveryRequests,
    DeferredToolRequests,
    LoopResult,
)
from loom.core.middleware import MiddlewareStack
from loom.core.policy import Policy, PolicyMode
from loom.core.registry import ToolRegistry
from loom.core.tools import Tool
from loom.core.types import StopReason
from loom.middleware.planning import Plan, PlanningMiddleware


@dataclass
class ParadigmAgent:
    """A small facade exposing the governed loop and paradigm audit state."""

    loop: AgentLoop
    paradigm: str
    max_steps: int | None = None
    _pending_resume: dict[str, Any] | None = field(default=None, init=False, repr=False)

    @property
    def journal(self) -> CoreJournal:
        return self.loop.journal

    @property
    def ledger(self) -> UsageLedger:
        return self.loop.ledger

    @property
    def model(self):
        return self.loop.model

    async def run(self, prompt: str):
        try:
            result = await self.loop.run(prompt)
        except (KeyError, TypeError, ValueError) as exc:
            self.journal.append("observation", error=str(exc))
            result = LoopResult(output=str(exc), usage=self.ledger.usage,
                                stop_reason=StopReason(code="invalid_model_output", message=str(exc)))
        _attach_trace(result, self.journal)
        self._set_resume_state(result, {})
        return result

    async def resume(self, pause_token: str, *, approve: bool, reason: str = ""):
        state = self._pending_resume
        if state is None:
            raise RuntimeError("no paradigm pause is pending")
        if pause_token != state["token"]:
            raise ValueError("pause token does not match the pending paradigm pause")
        result = await self.loop.resume(pause_token, approve=approve, reason=reason)
        _attach_trace(result, self.journal)
        self._set_resume_state(result, state)
        return result

    def _set_resume_state(self, result: Any, state: dict[str, Any]) -> None:
        if isinstance(result, _PAUSE_RESULTS):
            self._pending_resume = {**state, "token": result.pause_token}
        else:
            self._pending_resume = None

    def run_sync(self, prompt: str):
        import asyncio
        return asyncio.run(self.run(prompt))


def _attach_trace(result: Any, journal: CoreJournal) -> None:
    """Expose a stable trace on loop results without changing core semantics."""
    if isinstance(result, LoopResult):
        result.paradigm_events = journal.snapshot()


def _effective_budget(budget: Budget | None, max_steps: int | None) -> Budget:
    source = budget or Budget()
    if max_steps is None or (source.steps is not None and source.steps <= max_steps):
        return source
    values = dict(source.__dict__)
    values["steps"] = max_steps
    return Budget(**values)


def _make_agent(
    model,
    tools: Iterable[Tool],
    *,
    budget: Budget | None,
    max_steps: int | None,
    policy: Policy | PolicyMode,
    middleware: Iterable[Any],
    journal: CoreJournal | None = None,
    ledger: UsageLedger | None = None,
    paradigm: str,
    prepare=None,
) -> ParadigmAgent:
    selected = policy if isinstance(policy, Policy) else Policy(policy)
    shared_journal = journal or CoreJournal()
    shared_ledger = ledger or UsageLedger(_effective_budget(budget, max_steps))
    stack = MiddlewareStack([item for item in middleware if item is not None])
    selected_tools = list(tools)
    for item in stack.items:
        selected_tools.extend(getattr(item, "tools", ()))
    loop = AgentLoop(
        model, ToolRegistry(selected_tools), policy=selected, ledger=shared_ledger,
        middleware=stack, journal=shared_journal, prepare=prepare,
    )
    return ParadigmAgent(loop, paradigm, max_steps)


class _ReactJournalMiddleware:
    """Record explicit model thoughts, actions, and observations."""

    name = "react_journal"

    def __init__(self, journal: CoreJournal):
        self.journal = journal

    async def before_run(self, context, prompt):
        self.journal.append("thought", text=prompt)

    async def before_model(self, context, request):
        return None

    async def on_model_call(self, context, request, call):
        events = await call(request)
        for event in events:
            if event.kind == "text":
                self.journal.append("thought", text=event.text)
            elif event.kind == "tool_call":
                self.journal.append("action", name=event.tool_name, args=dict(event.tool_args))
        return events

    async def after_run(self, context, result):
        for event in reversed(self.journal.events):
            if event["kind"] == "tool_outcome":
                self.journal.append("observation", call_id=event["call_id"], output=event["output"])
                break


class _JournalMiddleware:
    name = "paradigm_journal"

    def __init__(self, journal: CoreJournal):
        self.journal = journal

    async def before_run(self, context, prompt):
        return None

    async def before_model(self, context, request):
        return None

    async def on_model_call(self, context, request, call):
        return await call(request)

    async def after_run(self, context, result):
        return None


def react_agent(*, model, tools=(), budget=None, policy=PolicyMode.DEFAULT,
                middleware=(), max_steps: int | None = 10, prepare=None):
    """Build a ReAct agent with explicit thought/action/observation journaling.

    ``simple_agent`` is an implicit loop with no extra trajectory contract;
    this preset adds an auditable explicit trace and a hard ``max_steps``.
    """
    journal = CoreJournal()
    agent = _make_agent(model, tools, budget=budget, max_steps=max_steps,
                        policy=policy, middleware=[_ReactJournalMiddleware(journal), *middleware], journal=journal,
                        paradigm="react", prepare=prepare)
    return agent


Planner = Callable[[str], Any]
Replanner = Callable[[str, dict[str, Any], str], Any]


def _parse_plan(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Plan):
        return [step.dump() for step in value.steps]
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = value.get("steps", [])
    if not isinstance(value, list):
        raise ValueError("planner must return a list of plan steps")
    return [{"id": str(item["id"]), "title": str(item["title"]),
             "detail": str(item.get("detail", ""))} for item in value]


async def _call_maybe_async(fn, *args):
    value = fn(*args)
    if hasattr(value, "__await__"):
        value = await value
    return value


@dataclass(kw_only=True)
class PlanExecuteAgent(ParadigmAgent):
    planning: PlanningMiddleware | None = None
    planner: Planner | None = None
    approve_plan: Callable[[Plan], Any] | None = None
    max_replans: int = 0
    replanner: Replanner | None = None
    approve_replan: Callable[[Plan], Any] | None = None
    stop_on_blocked: bool = True
    executions: int = field(default=0, init=False)
    replans: int = field(default=0, init=False)
    _started: bool = field(default=False, init=False, repr=False)

    @property
    def plan(self) -> Plan | None:
        return self.planning.plan if self.planning is not None else None

    async def run(self, prompt: str):
        """Plan, gate the plan, execute it, then replan blocked steps on demand.

        An initial rejection returns ``plan_rejected`` with an empty tool
        journal: no tool is ever executed before the plan is approved.
        """
        if self.planning is None:
            raise RuntimeError("plan_execute agent is missing its PlanningMiddleware")
        if self._started:
            # The loop is a single growing conversation and the journal is
            # append-only: replaying another task through the same agent would
            # reuse the previous plan and cached tool outcomes.
            raise RuntimeError("plan_execute agent can only run one task; build a new agent")
        self._started = True
        self.executions, self.replans = 0, 0
        self.journal.append("plan_execute_started", prompt=prompt, max_replans=self.max_replans)
        approved = await self._propose(prompt)
        if isinstance(approved, LoopResult):
            return approved
        result = await self._execute(prompt)
        if isinstance(result, _PAUSE_RESULTS):
            self._set_resume_state(result, self._execution_resume_state(prompt))
            return result
        return await self._finish_control_loop(prompt, result)

    async def resume(self, pause_token: str, *, approve: bool, reason: str = ""):
        state = self._pending_resume
        if state is None or state.get("phase") != "execute":
            raise RuntimeError("no plan_execute pause is pending")
        if pause_token != state["token"]:
            raise ValueError("pause token does not match the pending plan_execute pause")
        result = await self.loop.resume(pause_token, approve=approve, reason=reason)
        if isinstance(result, _PAUSE_RESULTS):
            self._set_resume_state(result, state)
            _attach_trace(result, self.journal)
            return result
        self._finish_execution(result, state["version"], state["before"])
        result = await self._finish_control_loop(state["prompt"], result)
        _attach_trace(result, self.journal)
        if not isinstance(result, _PAUSE_RESULTS):
            self._set_resume_state(result, {})
        return result

    async def _finish_control_loop(self, prompt: str, result: Any):
        while True:
            unfinished = _unfinished_steps(self.planning.plan, self.journal)
            if not self.stop_on_blocked or not unfinished:
                return result
            if self.replans >= self.max_replans:
                self.journal.append("replan_exhausted", replans=self.replans,
                                    max_replans=self.max_replans,
                                    steps=[step_id for step_id, _ in unfinished])
                result = _plan_stopped(
                    result,
                    StopReason(code="replan_exhausted",
                               message=f"replan budget exhausted ({self.max_replans})"),
                )
                return result
            self.replans += 1
            approved = await self._propose(prompt, replan_from=result.output)
            if isinstance(approved, LoopResult):
                return _plan_stopped(result, approved.stop_reason)
            result = await self._execute(prompt, resumed=_resumed_steps(approved))
            if isinstance(result, _PAUSE_RESULTS):
                self._set_resume_state(result, self._execution_resume_state(prompt))
                return result

    async def _propose(self, prompt: str, *, replan_from: str | None = None):
        """Create one plan, record it, and gate it before any execution.

        Returns the approved :class:`Plan`, or a terminal :class:`LoopResult`
        for a planner failure or a rejection.
        """
        attempt = self.replans
        try:
            raw = await self._plan_source(prompt, replan_from)
            plan = self.planning.write_plan(_parse_plan(raw))
        except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            self.journal.append("plan_rejected", attempt=attempt,
                                version=_plan_version(self.planning.plan), reason=str(exc))
            return _stopped(f"invalid plan: {exc}", self.journal, self.ledger.usage,
                            StopReason(code="plan_rejected", message=f"invalid plan: {exc}"))
        approver = self.approve_plan if attempt == 0 else self.approve_replan or self.approve_plan
        approved = True if approver is None else await _call_maybe_async(approver, self.planning.plan)
        self.journal.append("plan_approval", version=plan["version"], attempt=attempt,
                            approved=bool(approved), steps=[step["id"] for step in plan["steps"]])
        if not approved:
            reason = "plan approval rejected" if attempt == 0 else "replan approval rejected"
            self.journal.append("plan_execute_stopped", reason="plan_rejected")
            return _stopped(reason, self.journal, self.ledger.usage,
                            StopReason(code="plan_rejected", message=reason))
        return self.planning.plan

    async def _plan_source(self, prompt: str, replan_from: str | None):
        if self.planner is None:
            return [{"id": "task", "title": prompt}]
        if replan_from is None:
            raw = await _call_maybe_async(self.planner, prompt)
            return [{"id": "task", "title": prompt}] if raw is None else raw
        previous = self.planning.plan.dump()
        if self.replanner is not None:
            return await _call_maybe_async(self.replanner, prompt, previous, replan_from)
        if _accepts_replan(self.planner):
            return await _call_maybe_async(self.planner, prompt, previous, replan_from)
        return await _call_maybe_async(self.planner, prompt)

    async def _execute(self, prompt: str, *, resumed: dict[str, str] | None = None):
        """Run the approved plan in the loop and record how each step advanced."""
        self.executions += 1
        version = self.planning.plan.version
        before = {step.id: step.status for step in self.planning.plan.steps}
        self.journal.append("plan_execution_started", version=version, execution=self.executions,
                            steps=self.planning.plan.dump()["steps"])
        result = await self._loop_run(_execution_prompt(prompt, self.planning.plan, resumed))
        if isinstance(result, _PAUSE_RESULTS):
            # A tool approval (or write recovery) is outstanding.  The run must
            # reach the caller as a resumable pause, never as stale output.
            self.journal.append("plan_execution_paused", version=version,
                                execution=self.executions, pending=len(result.requests))
            _attach_trace(result, self.journal)
            return result
        self._finish_execution(result, version, before)
        _attach_trace(result, self.journal)
        return result

    def _finish_execution(self, result: Any, version: int, before: dict[str, str]) -> None:
        changed = _progressed(before, self.planning.plan)
        self.journal.append("plan_execution_finished", version=version, execution=self.executions,
                            stop_reason=_stop_code(result), progressed=changed,
                            steps=self.planning.plan.dump()["steps"])

    def _execution_resume_state(self, prompt: str) -> dict[str, Any]:
        started = next(
            event for event in reversed(self.journal.events)
            if event["kind"] == "plan_execution_started"
        )
        return {
            "phase": "execute", "prompt": prompt, "version": started["version"],
            "before": {step["id"]: step["status"] for step in started["steps"]},
            "resumed": None,
        }

    async def _loop_run(self, prompt: str):
        try:
            return await self.loop.run(prompt)
        except (KeyError, TypeError, ValueError) as exc:
            self.journal.append("observation", error=str(exc))
            return LoopResult(output=str(exc), usage=self.ledger.usage,
                              stop_reason=StopReason(code="invalid_model_output", message=str(exc)))

_PAUSE_RESULTS = (DeferredToolRequests, DeferredRecoveryRequests)
STEP_ACTIVE = {"in_progress": "pending", "completed": "pending"}


def _accepts_replan(fn: Any) -> bool:
    """Report whether ``fn`` can accept ``(prompt, previous_plan, feedback)``."""
    try:
        inspect.signature(fn).bind("", {}, "")
    except (TypeError, ValueError):
        return False
    return True


def _plan_version(plan: Plan | None) -> int | None:
    return None if plan is None else plan.version


#: Statuses that mean "this step has not delivered its outcome yet".
_UNFINISHED = frozenset({"pending", "in_progress"})
#: Statuses that mean "this step tried and failed", which warrants a replan.
_FAILED = frozenset({"blocked", "failed"})


def _unfinished_steps(plan: Plan, journal: CoreJournal) -> list[tuple[str, str]]:
    """Return the steps that still need a replan, as ``(step_id, status)``.

    ``PlanningMiddleware.after_run`` turns a failed execution into one
    ``plan_replanned`` event and can leave the touched step ``pending`` again.
    The same happens when a retried call is served from the journal cache: the
    execution reports no progress.  A step that is still pending after either
    signal is *unfinished*, not done: reporting success there would silently
    complete a plan that never delivered.
    """
    finished = [event for event in journal.events
                if event["kind"] == "plan_execution_finished"]
    last_execution = finished[-1]["seq"] if finished else -1
    stalled = bool(finished) and finished[-1].get("progressed") is False
    replanned_since = stalled or any(
        event["kind"] == "plan_replanned" and event["seq"] > last_execution
        for event in journal.events)
    unfinished = []
    for step in plan.steps:
        if step.status in _FAILED:
            unfinished.append((step.id, step.status))
        elif step.status in _UNFINISHED and replanned_since:
            unfinished.append((step.id, "unfinished"))
    return unfinished


def _resumed_steps(approved: Plan) -> dict[str, str]:
    """Reset reused replan steps to ``pending`` and report their intended end state.

    A replan must not smuggle in status transitions: every step the replanner
    marks ``completed`` or ``in_progress`` is reset to pending, and the
    executor is the only place a step status may advance.
    """
    wanted = {step.id: step.status for step in approved.steps}
    for step in approved.steps:
        if step.status in STEP_ACTIVE:
                step.status = "pending"
    return {step.id: wanted[step.id] for step in approved.steps
            if step.status == "pending" and wanted[step.id] != "pending"}


def _progressed(before: dict[str, str], plan: Plan) -> bool:
    after = {step.id: step.status for step in plan.steps}
    return any(after.get(step_id) != status for step_id, status in before.items())


def _stop_code(result: Any) -> str | None:
    return getattr(getattr(result, "stop_reason", None), "code", None)


def _execution_prompt(prompt: str, plan: Plan, resumed: dict[str, str] | None) -> str:
    lines = [f"Execute this approved plan for: {prompt}", json.dumps(plan.dump())]
    for step in plan.steps:
        status = (resumed or {}).get(step.id)
        if status is not None:
            lines.append(
                f"Step {step.id!r} is pending again after the replan; it is expected to end as "
                f"{status!r}: call update_step(step_id={step.id!r}, status=...) as usual."
            )
    return "\n".join(lines)


def _stopped(output: str, journal: CoreJournal, usage: UsageLedger | None,
             reason: StopReason) -> LoopResult:
    result = LoopResult(output=output, usage=usage, stop_reason=reason, events=())
    _attach_trace(result, journal)
    return result


def _plan_stopped(result: Any, reason: StopReason | None) -> LoopResult:
    """Re-stamp a finished or paused execution as a planned stop.

    A pending tool approval cannot carry a terminal stop reason, so it is
    replaced by a terminal result that names the plan-level reason while
    keeping the journal trace visible.
    """
    if reason is None:
        return result
    if isinstance(result, _PAUSE_RESULTS):
        stopped = LoopResult(output=reason.message, usage=None, stop_reason=reason, events=())
    else:
        stopped = LoopResult(output=getattr(result, "output", "") or reason.message,
                             usage=getattr(result, "usage", None), stop_reason=reason,
                             events=getattr(result, "events", ()))
    stopped.paradigm_events = [*getattr(result, "paradigm_events", ())]
    return stopped


def plan_execute_agent(*, model, tools=(), budget=None, policy=PolicyMode.DEFAULT,
                       middleware=(), planner: Planner | None = None,
                       approve_plan: Callable[[Plan], Any] | None = None,
                       max_replans: int = 1, replanner: Replanner | None = None,
                       approve_replan: Callable[[Plan], Any] | None = None, prepare=None):
    """Build a governed plan-then-execute preset.

    ``planner`` is injectable for deterministic plans; when omitted, one
    single-step plan is created.  ``approve_plan`` gates the plan itself: a
    rejection stops the run with ``plan_rejected`` before any tool executes.
    Blocked steps trigger at most ``max_replans`` replans, each of which is
    re-gated, and every plan/execution event shares one journal and ledger.
    Tool approvals still pause and resume through the shared loop.
    """
    if max_replans < 0:
        raise ValueError("max_replans must be >= 0")
    journal = CoreJournal()
    planning = PlanningMiddleware(journal=journal)
    agent = _make_agent(model, tools, budget=budget, max_steps=None,
                        policy=policy, middleware=[planning, *middleware],
                        journal=journal, paradigm="plan_execute", prepare=prepare)
    return PlanExecuteAgent(loop=agent.loop, paradigm=agent.paradigm, max_steps=None,
                            planning=planning, planner=planner, approve_plan=approve_plan,
                            max_replans=max_replans, replanner=replanner,
                            approve_replan=approve_replan)

@dataclass
class ReflexionAgent(ParadigmAgent):
    evaluator: Callable[[str, Any], Any] | None = None
    max_retries: int = 2

    async def run(self, prompt: str):
        reflection = ""
        result = None
        for attempt in range(self.max_retries + 1):
            result = await self._attempt(prompt, reflection, attempt)
            if isinstance(result, _PAUSE_RESULTS):
                self._set_resume_state(result, {
                    "phase": "attempt", "prompt": prompt,
                    "reflection": reflection, "attempt": attempt,
                })
                return result
            result, reflection, done = await self._evaluate(prompt, reflection, attempt, result)
            if done:
                return result
        self.journal.append("reflexion_exhausted", max_retries=self.max_retries)
        result = _stopped(
            f"retry budget exhausted ({self.max_retries})", self.journal,
            self.ledger.usage,
            StopReason(code="reflexion_exhausted", message=f"retry budget exhausted ({self.max_retries})"),
        )
        return result

    async def resume(self, pause_token: str, *, approve: bool, reason: str = ""):
        state = self._pending_resume
        if state is None or state.get("phase") != "attempt":
            raise RuntimeError("no reflexion pause is pending")
        if pause_token != state["token"]:
            raise ValueError("pause token does not match the pending reflexion pause")
        result = await self.loop.resume(pause_token, approve=approve, reason=reason)
        if isinstance(result, _PAUSE_RESULTS):
            self._set_resume_state(result, state)
            return result
        result, reflection, done = await self._evaluate(
            state["prompt"], state["reflection"], state["attempt"], result,
        )
        if done:
            self._set_resume_state(result, {})
            _attach_trace(result, self.journal)
            return result
        for attempt in range(state["attempt"] + 1, self.max_retries + 1):
            result = await self._attempt(state["prompt"], reflection, attempt)
            if isinstance(result, _PAUSE_RESULTS):
                self._set_resume_state(result, {
                    "phase": "attempt", "prompt": state["prompt"],
                    "reflection": reflection, "attempt": attempt,
                })
                return result
            result, reflection, done = await self._evaluate(
                state["prompt"], reflection, attempt, result,
            )
            if done:
                self._set_resume_state(result, {})
                _attach_trace(result, self.journal)
                return result
        self.journal.append("reflexion_exhausted", max_retries=self.max_retries)
        result = _stopped(
            f"retry budget exhausted ({self.max_retries})", self.journal, self.ledger.usage,
            StopReason(code="reflexion_exhausted", message=f"retry budget exhausted ({self.max_retries})"),
        )
        self._set_resume_state(result, {})
        return result

    async def _attempt(self, prompt: str, reflection: str, attempt: int):
        current = prompt if not reflection else f"{prompt}\nPrevious reflection: {reflection}"
        self.journal.append("attempt", number=attempt)
        result = await self._loop_run(current)
        if isinstance(result, _PAUSE_RESULTS):
            self.journal.append("reflexion_paused", attempt=attempt)
        return result

    async def _evaluate(self, prompt: str, reflection: str, attempt: int, result: Any):
        output = getattr(result, "output", "")
        if _stop_code(result) is not None:
            return result, reflection, True
        if self.evaluator is None:
            self.journal.append("evaluation", attempt=attempt, passed=True, reason="no evaluator configured")
            return result, reflection, True
        verdict = await _call_maybe_async(self.evaluator, prompt, output)
        passed, reason = _evaluation(verdict)
        self.journal.append("evaluation", attempt=attempt, passed=passed, reason=reason)
        if passed:
            return result, reflection, True
        reflection = reason or "revise the previous attempt"
        self.journal.append("reflection", attempt=attempt, text=reflection)
        return result, reflection, False

    async def _loop_run(self, prompt):
        try:
            return await self.loop.run(prompt)
        except (KeyError, TypeError, ValueError) as exc:
            self.journal.append("observation", error=str(exc))
            return LoopResult(output=str(exc), usage=self.ledger.usage,
                              stop_reason=StopReason(code="invalid_model_output", message=str(exc)))


def _evaluation(value: Any) -> tuple[bool, str]:
    if isinstance(value, tuple):
        return bool(value[0]), str(value[1]) if len(value) > 1 else ""
    if isinstance(value, dict):
        return bool(value.get("passed", value.get("ok", False))), str(value.get("reason", ""))
    return bool(value), ""


def reflexion_agent(*, model, tools=(), budget=None, policy=PolicyMode.DEFAULT,
                    middleware=(), evaluator=None, max_retries: int = 2, prepare=None):
    """Build an execute-evaluate-reflect-retry agent with shared governance.

    ``evaluator(task, output)`` returns ``(passed, reason)`` (or a boolean).
    Without an evaluator the first completed attempt is returned without
    pretending to evaluate it.  Retries share the journal and ledger; a
    exhausted retry budget is an explicit ``reflexion_exhausted`` stop.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    journal = CoreJournal()
    agent = _make_agent(model, tools, budget=budget, max_steps=None,
                        policy=policy, middleware=[_JournalMiddleware(journal), *middleware],
                        journal=journal, paradigm="reflexion", prepare=prepare)
    return ReflexionAgent(agent.loop, agent.paradigm, None, evaluator, max_retries)


@dataclass
class DebateAgent(ParadigmAgent):
    perspectives: Sequence[str] = ()
    judge: Callable[[str, Sequence[str]], Any] | None = None
    max_rounds: int = 2

    async def run(self, prompt: str):
        views: list[str] = []
        for round_number in range(self.max_rounds):
            self.journal.append("round", number=round_number)
            for perspective_index, perspective in enumerate(self.perspectives):
                context = "\nPrevious viewpoints:\n" + "\n".join(views) if views else ""
                result = await self._loop_run(f"Debate as {perspective}: {prompt}{context}")
                if isinstance(result, _PAUSE_RESULTS):
                    self.journal.append("debate_paused", round=round_number, perspective=perspective)
                    self._set_resume_state(result, {
                        "phase": "viewpoint", "prompt": prompt, "views": views,
                        "round": round_number, "perspective_index": perspective_index,
                    })
                    return result
                if _stop_code(result) is not None:
                    _attach_trace(result, self.journal)
                    return result
                view = getattr(result, "output", "")
                views.append(view)
                self.journal.append("viewpoint", round=round_number, perspective=perspective, text=view)
        return await self._verdict(prompt, views)

    async def resume(self, pause_token: str, *, approve: bool, reason: str = ""):
        state = self._pending_resume
        if state is None or state.get("phase") != "viewpoint":
            raise RuntimeError("no debate pause is pending")
        if pause_token != state["token"]:
            raise ValueError("pause token does not match the pending debate pause")
        result = await self.loop.resume(pause_token, approve=approve, reason=reason)
        if isinstance(result, _PAUSE_RESULTS):
            self._set_resume_state(result, state)
            return result
        if _stop_code(result) is not None:
            self._set_resume_state(result, {})
            _attach_trace(result, self.journal)
            return result
        views = list(state["views"])
        round_number = state["round"]
        perspective_index = state["perspective_index"]
        perspective = self.perspectives[perspective_index]
        view = getattr(result, "output", "")
        views.append(view)
        self.journal.append("viewpoint", round=round_number, perspective=perspective, text=view)
        for current_round in range(round_number, self.max_rounds):
            if current_round != round_number:
                self.journal.append("round", number=current_round)
            start = perspective_index + 1 if current_round == round_number else 0
            for index in range(start, len(self.perspectives)):
                perspective = self.perspectives[index]
                context = "\nPrevious viewpoints:\n" + "\n".join(views) if views else ""
                result = await self._loop_run(f"Debate as {perspective}: {state['prompt']}{context}")
                if isinstance(result, _PAUSE_RESULTS):
                    self.journal.append("debate_paused", round=current_round, perspective=perspective)
                    self._set_resume_state(result, {
                        "phase": "viewpoint", "prompt": state["prompt"], "views": views,
                        "round": current_round, "perspective_index": index,
                    })
                    return result
                if _stop_code(result) is not None:
                    self._set_resume_state(result, {})
                    _attach_trace(result, self.journal)
                    return result
                view = getattr(result, "output", "")
                views.append(view)
                self.journal.append("viewpoint", round=current_round, perspective=perspective, text=view)
        result = await self._verdict(state["prompt"], views)
        self._set_resume_state(result, {})
        return result

    async def _verdict(self, prompt: str, views: list[str]):
        decision = await _call_maybe_async(self.judge, prompt, views) if self.judge else (views[-1] if views else "")
        self.journal.append("verdict", rounds=self.max_rounds, decision=decision)
        result = LoopResult(output=str(decision), usage=self.ledger.usage, events=())
        _attach_trace(result, self.journal)
        return result

    async def _loop_run(self, prompt):
        try:
            return await self.loop.run(prompt)
        except (KeyError, TypeError, ValueError) as exc:
            self.journal.append("observation", error=str(exc))
            return LoopResult(output=str(exc), usage=self.ledger.usage,
                              stop_reason=StopReason(code="invalid_model_output", message=str(exc)))


def debate_agent(*, model, tools=(), budget=None, policy=PolicyMode.DEFAULT,
                 middleware=(), perspectives=("pro", "con"), judge=None,
                 max_rounds: int = 2, prepare=None):
    """Build a multi-perspective debate with a bounded host verdict.

    Each perspective is a governed model turn; ``judge`` receives the task
    and ordered viewpoints.  ``max_rounds`` bounds the debate and the verdict
    is journaled before returning.  If a perspective's tool approval is
    rejected, the governed loop continues with the rejection message; the
    resulting model output is recorded as that perspective's viewpoint and
    the debate still reaches the judge unless the loop reports a terminal
    stop.
    """
    if max_rounds < 1 or not perspectives:
        raise ValueError("max_rounds must be >= 1 and perspectives must not be empty")
    journal = CoreJournal()
    agent = _make_agent(model, tools, budget=budget, max_steps=None,
                        policy=policy, middleware=[_JournalMiddleware(journal), *middleware],
                        journal=journal, paradigm="debate", prepare=prepare)
    return DebateAgent(agent.loop, agent.paradigm, None, tuple(perspectives), judge, max_rounds)


__all__ = ["DebateAgent", "ParadigmAgent", "PlanExecuteAgent", "ReflexionAgent",
           "debate_agent", "plan_execute_agent", "react_agent", "reflexion_agent"]
