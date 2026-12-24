"""Structured planning middleware with a journal-backed closed loop."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from loom.core.tools import Tool

if TYPE_CHECKING:
    from loom.core.loop import CoreJournal

StepStatus = Literal["pending", "in_progress", "completed", "blocked", "cancelled"]


@dataclass
class PlanStep:
    id: str
    title: str
    status: StepStatus = "pending"
    detail: str = ""

    def dump(self) -> dict[str, str]:
        return {"id": self.id, "title": self.title, "status": self.status, "detail": self.detail}


@dataclass
class Plan:
    steps: list[PlanStep] = field(default_factory=list)
    version: int = 0

    def dump(self) -> dict[str, Any]:
        return {"version": self.version, "steps": [step.dump() for step in self.steps]}


class PlanningMiddleware:
    name = "planning"

    def __init__(self, todos=(), *, journal: CoreJournal | None = None):
        if journal is None:
            from loom.core.loop import CoreJournal
            journal = CoreJournal()
        self.journal = journal
        self.plan = Plan()
        self.todos = list(todos)
        self.tools = [self._write_tool(), self._update_tool()]
        self._restore()

    def _write_tool(self) -> Tool:
        async def write_plan(steps: list[dict[str, Any]]) -> dict[str, Any]:
            return self.write_plan(steps)

        return Tool(
            "write_plan", "Create or replace the structured execution plan.", write_plan,
            side_effect="write", requires_approval=False,
            schema={"type": "object", "properties": {"steps": {"type": "array", "items": {
                "type": "object", "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "status": {"type": "string", "enum": [
                        "pending", "in_progress", "completed", "blocked", "cancelled",
                    ]},
                    "detail": {"type": "string"},
                }, "required": ["id", "title"],
            }}}, "required": ["steps"]},
        )

    def _update_tool(self) -> Tool:
        async def update_step(step_id: str, status: str, detail: str = "") -> dict[str, Any]:
            return self.update_step(step_id, status, detail)

        return Tool(
            "update_step", "Update one plan step and its status.", update_step,
            side_effect="write", requires_approval=False,
            schema={"type": "object", "properties": {
                "step_id": {"type": "string"}, "status": {"type": "string"},
                "detail": {"type": "string"},
            }, "required": ["step_id", "status"]},
        )

    def _content_hash(self) -> str:
        payload = json.dumps(self.plan.dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def _record(self, kind: str, **data: Any) -> None:
        self.journal.append(kind, plan_version=self.plan.version, content_hash=self._content_hash(),
                            steps=self.plan.dump()["steps"], **data)

    @staticmethod
    def _steps(raw: list[dict[str, Any]]) -> list[PlanStep]:
        for item in raw:
            if "id" not in item or "title" not in item:
                raise ValueError("each plan step requires 'id' and 'title'")
        steps = [PlanStep(
            id=str(item["id"]), title=str(item["title"]),
            status=item.get("status", "pending"), detail=str(item.get("detail", "")),
        ) for item in raw]
        if sum(step.status == "in_progress" for step in steps) > 1:
            raise ValueError("at most one in_progress plan step is allowed")
        return steps

    def write_plan(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        self.plan = Plan(self._steps(steps), self.plan.version + 1)
        self._record("plan_created")
        return self.plan.dump()

    def update_step(self, step_id: str, status: str, detail: str = "") -> dict[str, Any]:
        if status not in {"pending", "in_progress", "completed", "blocked", "cancelled"}:
            raise ValueError(f"invalid plan status: {status}")
        target = next((step for step in self.plan.steps if step.id == step_id), None)
        if target is None:
            raise ValueError(f"unknown plan step: {step_id}")
        if status == "in_progress" and any(step.id != step_id and step.status == "in_progress" for step in self.plan.steps):
            raise ValueError("at most one in_progress plan step is allowed")
        target.status, target.detail = status, detail
        self.plan.version += 1
        self._record("plan_step_updated", step_id=step_id, status=status, detail=detail)
        if status == "blocked":
            self._replan("step_blocked")
        return self.plan.dump()

    def _replan(self, reason: str) -> None:
        for step in self.plan.steps:
            if step.status == "in_progress":
                step.status = "blocked"
        self.plan.version += 1
        self._record("plan_replanned", reason=reason)

    def _restore(self) -> None:
        events = [event for event in self.journal.events if event["kind"] in {"plan_created", "plan_step_updated", "plan_replanned"}]
        if not events:
            return
        latest = events[-1]
        raw = latest.get("steps")
        if raw is None:
            raw = latest.get("plan", {}).get("steps", [])
        self.plan = Plan(self._steps(raw), int(latest.get("plan_version", 0)))

    async def before_run(self, context, prompt):
        values = getattr(context, "values", context.metadata)
        values["plan"] = self.plan.dump()
        values["todos"] = self.todos

    async def before_model(self, context, request):
        request.messages[:] = [message for message in request.messages if not (
            message.get("role") == "system" and message.get("content", "").startswith("[loom:plan]")
        )]
        payload = json.dumps(self.plan.dump(), sort_keys=True)
        request.messages.insert(0, {"role": "system", "content": f"[loom:plan] {payload}"})

    async def on_model_call(self, context, request, call):
        return await call(request)

    async def after_run(self, context, result):
        reason = getattr(getattr(result, "stop_reason", None), "code", None)
        if reason in {"tool_failed", "policy_denied"}:
            self._replan(reason)
        elif any(event["kind"] == "replan" for event in self.journal.events[-3:]):
            self._replan("approval_rejected")


__all__ = ["Plan", "PlanStep", "PlanningMiddleware"]
