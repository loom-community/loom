"""Contract tests for the governed multi-agent extension.

Assertions target semantic end values: shared ledger totals, journal audit
trail, approval gates, read-only isolation, and hard budget stops.
"""
import pytest

from loom import Budget, ScriptedModel, tool
from loom.core.loop import DeferredToolRequests
from loom.core.model import ModelEvent
from loom.core.policy import PolicyMode
from loom.extensions import ExtensionRegistry, TrustLevel
from loom.extensions.multiagent import (
    AgentSpec,
    handoff_team,
    parallel_team,
    pipeline_team,
    register,
    supervisor_team,
)


def _spec(name, responses, **kwargs):
    return AgentSpec(name=name, model=ScriptedModel(responses), **kwargs)


async def test_supervisor_delegates_and_charges_shared_ledger_once():
    worker = _spec("researcher", [ModelEvent(kind="text", text="findings", input_tokens=3, output_tokens=4)])
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "look up X"}),
        "synthesis",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker], budget=Budget(tokens=100))
    result = await team.run("answer X")
    assert result.output == "synthesis"
    assert result.stop_reason is None
    assert result.workers[0]["output"] == "findings"
    assert team.ledger.usage.input_tokens == 3
    assert team.ledger.usage.output_tokens == 4
    kinds = [event["kind"] for event in team.journal.events]
    assert kinds[0] == "team_started" and kinds[-1] == "team_result"
    assert "delegation" in kinds
    assert any(event["kind"] == "tool_outcome" and "findings" in str(event["output"])
               for event in team.journal.events)


async def test_supervisor_worker_history_is_isolated_and_role_scoped():
    worker = _spec("researcher", ["ok"], instructions="You are a researcher.")
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "subtask"}),
        "done",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker])
    await team.run("parent task")
    messages = worker.model.calls[0].messages
    assert messages[0] == {"role": "system", "content": "You are a researcher."}
    assert messages[-1] == {"role": "user", "content": "subtask"}
    assert not any("parent task" in str(message.get("content", "")) for message in messages)


async def test_supervisor_workers_are_read_only_by_default():
    called = []

    @tool(side_effect="write")
    def write_file(content: str) -> str:
        """Write a file."""
        called.append(content)
        return "written"

    worker = _spec("writer", [
        ModelEvent(kind="tool_call", tool_name="write_file", tool_args={"content": "x"}),
        "should not reach",
    ], tools=(write_file,))
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_writer", tool_args={"task": "write"}),
        "done",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker])
    result = await team.run("write something")
    assert called == []
    assert result.workers[0]["status"] == "error"


async def test_supervisor_write_delegation_requires_approval():
    called = []

    @tool(side_effect="write")
    def write_file(content: str) -> str:
        """Write a file."""
        called.append(content)
        return "written"

    worker = _spec("writer", [
        ModelEvent(kind="tool_call", tool_name="write_file", tool_args={"content": "x"}),
        "written ok",
    ], tools=(write_file,))
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_writer", tool_args={"task": "write"}),
        "done",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker], read_only=False)
    pending = await team.run("write something")
    assert isinstance(pending, DeferredToolRequests)
    assert called == []
    result = await team.resume(pending.pause_token, approve=True)
    assert called == ["x"]
    assert result.output == "done"
    assert result.workers[0]["status"] == "success"


async def test_supervisor_write_delegation_rejection_runs_no_worker():
    worker = _spec("writer", ["should not run"])
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_writer", tool_args={"task": "write"}),
        "cancelled",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker], read_only=False)
    pending = await team.run("write something")
    result = await team.resume(pending.pause_token, approve=False, reason="not allowed")
    assert result.output == "cancelled"
    assert result.workers == []
    assert worker.model.calls == []


async def test_supervisor_hard_step_budget_stops_team():
    worker = _spec("researcher", ["findings"])
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "x"}),
        "synthesis",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker], budget=Budget(steps=2))
    result = await team.run("answer X")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "steps_exceeded"
    assert team.ledger.steps == 2


async def test_handoff_routes_and_carries_transcript():
    triage = _spec("triage", [
        ModelEvent(kind="tool_call", tool_name="transfer_to_writer", tool_args={"message": "draft please"}),
    ])
    writer = _spec("writer", ["final report"])
    team = handoff_team(workers=[triage, writer], budget=Budget(steps=10))
    result = await team.run("produce a report")
    assert result.output == "final report"
    assert [item["name"] for item in result.workers] == ["triage", "writer"]
    handoffs = [event for event in team.journal.events if event["kind"] == "handoff"]
    assert handoffs == [{"seq": handoffs[0]["seq"], "kind": "handoff", "from": "triage",
                         "to": "writer", "message": "draft please"}]
    writer_prompt = writer.model.calls[0].messages[-1]["content"]
    assert "produce a report" in writer_prompt
    assert "draft please" in writer_prompt
    assert "triage:" in writer_prompt


async def test_handoff_bound_is_hard():
    left = _spec("left", [ModelEvent(kind="tool_call", tool_name="transfer_to_right", tool_args={})])
    right = _spec("right", [ModelEvent(kind="tool_call", tool_name="transfer_to_left", tool_args={})])
    team = handoff_team(workers=[left, right], max_handoffs=1)
    result = await team.run("ping pong")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "handoffs_exceeded"
    assert len(result.workers) == 2


async def test_pipeline_feeds_previous_output_forward():
    drafter = _spec("drafter", ["draft text"])
    editor = _spec("editor", ["polished text"])
    team = pipeline_team(workers=[drafter, editor])
    result = await team.run("write a note")
    assert result.output == "polished text"
    assert [item["name"] for item in result.workers] == ["drafter", "editor"]
    editor_prompt = editor.model.calls[0].messages[-1]["content"]
    assert "write a note" in editor_prompt
    assert "draft text" in editor_prompt
    stages = [event["stage"] for event in team.journal.events if event["kind"] == "stage_result"]
    assert stages == ["drafter", "editor"]


async def test_parallel_fan_out_with_reducer():
    left = _spec("left", ["left view"])
    right = _spec("right", ["right view"])
    team = parallel_team(workers=[left, right], aggregator=lambda task, outputs: " | ".join(outputs))
    result = await team.run("compare")
    assert result.output == "left view | right view"
    assert len(left.model.calls) == 1 and len(right.model.calls) == 1
    assert {item["name"] for item in result.workers} == {"left", "right"}


async def test_parallel_judge_agent_aggregates():
    left = _spec("left", ["left view"])
    right = _spec("right", ["right view"])
    judge = _spec("judge", ["judged answer"])
    team = parallel_team(workers=[left, right], aggregator=judge)
    result = await team.run("compare")
    assert result.output == "judged answer"
    assert len(result.workers) == 3
    judge_prompt = judge.model.calls[0].messages[-1]["content"]
    assert "left view" in judge_prompt and "right view" in judge_prompt


async def test_parallel_token_budget_reconcile_is_atomic():
    left = _spec("left", [ModelEvent(kind="text", text="a", input_tokens=5, output_tokens=5)])
    right = _spec("right", [ModelEvent(kind="text", text="b", input_tokens=5, output_tokens=5)])
    team = parallel_team(workers=[left, right], budget=Budget(tokens=15))
    result = await team.run("compare")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "tokens_exceeded"
    assert team.ledger.usage.input_tokens + team.ledger.usage.output_tokens == 10


def test_register_requires_catalog_entry():
    with pytest.raises(PermissionError):
        register(ExtensionRegistry())
    registry = ExtensionRegistry(catalog={"multiagent": {
        "permissions": ("agent.delegate",), "scope": ("agent.delegate",)}})
    extension = register(registry)
    assert extension.trust is TrustLevel.CATALOG
    assert extension.requires_approval is True
    assert registry.get("multiagent", kind="team").name == "multiagent"


def test_team_rejects_duplicate_and_empty_workers():
    worker = _spec("same", ["x"])
    with pytest.raises(ValueError):
        pipeline_team(workers=[])
    with pytest.raises(ValueError):
        pipeline_team(workers=[worker, _spec("same", ["y"])])


async def test_supervisor_max_delegations_is_a_hard_cap():
    worker = _spec("researcher", ["first", "second"])
    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "one"}),
        ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "two"}),
        "done",
    ])
    team = supervisor_team(supervisor=supervisor, workers=[worker], max_delegations=1)
    result = await team.run("delegate twice")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "tool_calls_exceeded"
    assert len(result.workers) == 1


async def test_worker_exhaustion_stops_pipeline_before_next_stage():
    empty = _spec("drafter", [])
    editor = _spec("editor", ["should not run"])
    team = pipeline_team(workers=[empty, editor])
    result = await team.run("write")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "model_exhausted"
    assert [item["name"] for item in result.workers] == ["drafter"]
    assert editor.model.calls == []


async def test_explore_policy_denies_supervisor_write_tools():
    @tool(side_effect="write")
    def write_file(content: str) -> str:
        """Write a file."""
        return "written"

    supervisor = _spec("lead", [
        ModelEvent(kind="tool_call", tool_name="write_file", tool_args={"content": "x"}),
        "done",
    ], tools=(write_file,))
    team = supervisor_team(supervisor=supervisor, workers=[_spec("w", ["ok"])],
                           policy=PolicyMode.EXPLORE)
    result = await team.run("write")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "policy_denied"


async def test_parallel_worker_failure_keeps_partial_outputs():
    broken = _spec("broken", [ModelEvent(kind="tool_call", tool_name="missing_tool", tool_args={})])
    healthy = _spec("healthy", ["healthy view"])
    team = parallel_team(workers=[broken, healthy])
    result = await team.run("compare")
    assert result.stop_reason is not None
    assert result.stop_reason.code == "worker_failed"
    assert "healthy view" in result.output
    assert {item["name"]: item["status"] for item in result.workers} == {
        "broken": "error", "healthy": "success"}


def test_handoff_rejects_unknown_entry_and_hides_self_transfer():
    triage = _spec("triage", ["ok"])
    with pytest.raises(ValueError):
        handoff_team(workers=[triage], entry="nope")


async def test_handoff_transfer_tools_exclude_self():
    triage = _spec("triage", ["answer directly"])
    specialist = _spec("specialist", ["unused"])
    team = handoff_team(workers=[triage, specialist])
    await team.run("question")
    offered = {schema["name"] for schema in triage.model.calls[0].tools}
    assert "transfer_to_specialist" in offered
    assert "transfer_to_triage" not in offered


def test_entrypoint_discovery_registers_catalog_team():
    registry = ExtensionRegistry(catalog={
        "rsi": {"permissions": ("workflow.read", "archive.write"),
                "scope": ("workflow.evaluate", "archive.write")},
        "multiagent": {"permissions": ("agent.delegate",), "scope": ("agent.delegate",)},
    })
    found = {extension.name: extension for extension in registry.discover()}
    assert "multiagent" in found and "rsi" in found
    assert found["multiagent"].kind == "team"
    assert found["multiagent"].trust is TrustLevel.CATALOG
    assert found["multiagent"].value.supervisor_team is supervisor_team
