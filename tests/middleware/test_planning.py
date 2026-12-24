"""Contract tests for the planning middleware closed loop."""
from __future__ import annotations

import pytest

from loom import Budget, ScriptedModel, deep_agent, tool
from loom.core.loop import CoreJournal, DeferredToolRequests
from loom.middleware import PlanningMiddleware


def _call(name: str, arguments: dict) -> dict:
    return {"tool_call": {"name": name, "arguments": arguments}}


@pytest.mark.asyncio
async def test_plan_progress_failure_replan_and_journal_restore():
    @tool(side_effect="read")
    async def explode() -> str:
        raise RuntimeError("boom")

    agent = deep_agent(
        model=ScriptedModel([
            _call("write_plan", {"steps": [
                {"id": "a", "title": "A", "status": "in_progress"},
                {"id": "b", "title": "B", "status": "pending"},
            ]}),
            _call("update_step", {"step_id": "a", "status": "completed"}),
            _call("update_step", {"step_id": "b", "status": "in_progress"}),
            _call("explode", {}),
        ]),
        tools=[explode],
        budget=Budget(steps=20),
    )

    result = await agent.run("plan then fail")

    assert result.stop_reason is not None
    assert result.stop_reason.code == "tool_failed"
    journal = agent.loop.journal
    kinds = [event["kind"] for event in journal.events]
    assert "plan_created" in kinds
    assert "plan_step_updated" in kinds
    assert "plan_replanned" in kinds
    for event in journal.events:
        if event["kind"].startswith("plan_"):
            assert "plan_version" in event
            assert "content_hash" in event

    restored = PlanningMiddleware(journal=CoreJournal.restore(journal.snapshot()))
    plan = restored.plan
    assert plan.version > 1
    by_id = {step.id: step for step in plan.steps}
    assert by_id["a"].status == "completed"
    assert by_id["b"].status == "blocked"


@pytest.mark.asyncio
async def test_current_plan_is_injected_into_every_model_request():
    model = ScriptedModel([
        _call("write_plan", {"steps": [{"id": "a", "title": "A", "status": "in_progress"}]}),
        {"text": "done"},
    ])
    agent = deep_agent(model=model, budget=Budget(steps=10))

    result = await agent.run("plan")

    assert result.output == "done"
    assert len(model.calls) == 2
    injected = [
        message for message in model.calls[1].messages
        if message["role"] == "system" and "[loom:plan]" in message["content"]
    ]
    assert injected
    assert '"id": "a"' in injected[0]["content"] or '"id":"a"' in injected[0]["content"]


@pytest.mark.asyncio
async def test_approval_rejection_triggers_replan_and_preserves_completed_steps():
    @tool(side_effect="write", requires_approval=True)
    async def gated_write(value: str) -> str:
        return value

    agent = deep_agent(
        model=ScriptedModel([
            _call("write_plan", {"steps": [
                {"id": "done", "title": "Done", "status": "completed"},
                {"id": "next", "title": "Next", "status": "in_progress"},
            ]}),
            _call("gated_write", {"value": "x"}),
            {"text": "after rejection"},
        ]),
        tools=[gated_write],
        budget=Budget(steps=20),
    )

    pending = await agent.run("needs approval")
    assert isinstance(pending, DeferredToolRequests)
    before = agent.loop.journal.snapshot()
    result = await pending.resume(pending.pause_token, approve=False, reason="no")

    assert result.output == "after rejection"
    events = agent.loop.journal.events[len(before):]
    assert any(event["kind"] == "plan_replanned" for event in events)
    middleware = next(item for item in agent.loop.middleware.items if item.name == "planning")
    by_id = {step.id: step for step in middleware.plan.steps}
    assert by_id["done"].status == "completed"
    assert by_id["next"].status == "blocked"


@pytest.mark.asyncio
async def test_write_plan_rejects_multiple_in_progress_steps():
    middleware = PlanningMiddleware()
    write_plan = next(item for item in middleware.tools if item.name == "write_plan")

    with pytest.raises(ValueError, match="at most one in_progress"):
        await write_plan.call(steps=[
            {"id": "a", "title": "A", "status": "in_progress"},
            {"id": "b", "title": "B", "status": "in_progress"},
        ])


@pytest.mark.asyncio
async def test_update_step_rejects_second_in_progress_and_blocked_replans():
    middleware = PlanningMiddleware()
    write_plan = next(item for item in middleware.tools if item.name == "write_plan")
    update_step = next(item for item in middleware.tools if item.name == "update_step")
    await write_plan.call(steps=[
        {"id": "a", "title": "A", "status": "in_progress"},
        {"id": "b", "title": "B", "status": "pending"},
    ])

    with pytest.raises(ValueError, match="at most one in_progress"):
        await update_step.call(step_id="b", status="in_progress")

    version_before = middleware.plan.version
    await update_step.call(step_id="a", status="blocked")
    assert middleware.plan.version > version_before
    assert {step.id: step.status for step in middleware.plan.steps}["a"] == "blocked"
    assert any(event["kind"] == "plan_replanned" for event in middleware.journal.events)


def test_write_plan_schema_declares_step_item_shape():
    middleware = PlanningMiddleware()
    write_plan = next(item for item in middleware.tools if item.name == "write_plan")

    items = write_plan.schema["properties"]["steps"]["items"]

    assert items["required"] == ["id", "title"]
    assert set(items["properties"]) == {"id", "title", "status", "detail"}
    assert items["properties"]["status"]["enum"] == [
        "pending", "in_progress", "completed", "blocked", "cancelled",
    ]


@pytest.mark.asyncio
async def test_write_plan_reports_missing_step_fields_actionably():
    middleware = PlanningMiddleware()
    write_plan = next(item for item in middleware.tools if item.name == "write_plan")

    with pytest.raises(ValueError, match="each plan step requires 'id' and 'title'"):
        await write_plan.call(steps=[{"step_id": "s1", "description": "Load context"}])

    assert middleware.plan.steps == []
    assert middleware.plan.version == 0
