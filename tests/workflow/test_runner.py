from types import SimpleNamespace

import pytest

from loom import ScriptedModel, simple_agent
from loom.core import ModelEvent
from loom.workflow import (
    BudgetSpec,
    EdgeSpec,
    FileCheckpointStore,
    MemoryCheckpointStore,
    NodeBase,
    Runner,
    WorkflowSpec,
)
from loom.workflow.registry import Registry


def spec(nodes, edges=(), budget=None, state=None):
    return WorkflowSpec(name="runner_test", entry=nodes[0].id, nodes=nodes,
                        edges=list(edges), budget=budget, state=state or {})

@pytest.mark.asyncio
@pytest.mark.parametrize(("join", "quorum", "branch_count", "expected"), [("all", None, 3, True), ("any", None, 3, True), ("quorum", 2, 3, True), ("quorum", 3, 2, False)])
async def test_join_modes(join, quorum, branch_count, expected):
    branches = [NodeBase(id=f"b{i}", type="rule") for i in range(branch_count)]
    j = NodeBase(id="join", type="parallel", config={"_join": "join", "join": join, "quorum": quorum})
    edges = [EdgeSpec(source=b.id, target="join") for b in branches]
    result = await Runner(spec(branches + [j], edges)).run()
    assert ("join" in result.outputs) is expected
    assert result.status == ("completed" if expected else "failed")

@pytest.mark.asyncio
async def test_any_join_cancels_unfinished_branches():
    calls = []
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent"),
             NodeBase(id="join", type="parallel", config={"_join": "join", "join": "any"})]
    edges = [EdgeSpec(source="a", target="join"), EdgeSpec(source="b", target="join")]
    def execute(node, state, inputs):
        calls.append(node.id)
        return {"ok": True}
    result = await Runner(spec(nodes, edges), executor=execute).run()
    assert result.status == "completed"
    assert calls == ["a", "join"]
    assert result.outputs["b"] == {"cancelled": True}
    assert any(event["kind"] == "node_cancelled" and event["node_id"] == "b" for event in result.events)

@pytest.mark.asyncio
async def test_quorum_cancels_unfinished_and_skipped_branch_counts_as_terminal():
    nodes = [NodeBase(id="a", type="rule", when="False"), NodeBase(id="b", type="rule"),
             NodeBase(id="c", type="rule"), NodeBase(id="join", type="parallel", config={"_join": "join", "join": "quorum", "quorum": 2}),
             NodeBase(id="done", type="rule", config={"expr": True})]
    edges = [EdgeSpec(source="a", target="join"), EdgeSpec(source="b", target="join"), EdgeSpec(source="c", target="join"), EdgeSpec(source="join", target="done")]
    result = await Runner(spec(nodes, edges)).run()
    assert result.status == "completed"
    assert result.outputs["a"] == {"skipped": True}
    assert result.outputs["c"] == {"cancelled": True}
    assert result.outputs["done"]["value"] is True

@pytest.mark.asyncio
async def test_retry_edge_restarts_completed_downstream_and_checkpoint_keeps_counts():
    store = MemoryCheckpointStore()
    calls = []
    nodes = [NodeBase(id="work", type="agent", config={"result": {"writes": {"work": 1}}}), NodeBase(id="gate", type="gate", config={"checks": [{"expr": False}], "on_fail": "retry", "max_retries": 1}), NodeBase(id="down", type="agent", config={"result": {"writes": {"down": 1}}})]
    edges = [EdgeSpec(source="work", target="gate"), EdgeSpec(source="gate", target="work", kind="retry"), EdgeSpec(source="gate", target="down"), EdgeSpec(source="down", target="gate", kind="retry")]
    def execute(node, state, inputs):
        calls.append(node.id)
        if node.id == "gate" and calls.count("gate") == 1:
            return {"retry_requested": True, "max_retries": 1}
        return {"writes": {node.id: 1}} if node.id != "gate" else {}
    result = await Runner(spec(nodes, edges), store, execute).run(run_id="retry")
    assert result.status == "completed"
    assert [event["attempt"] for event in result.events if event["kind"] == "node_retry"] == [1]
    assert calls == ["work", "gate", "work", "gate", "down"]


@pytest.mark.asyncio
async def test_forced_ready_retry_checkpoint_is_honored_on_resume():
    store = MemoryCheckpointStore()
    calls = []
    nodes = [NodeBase(id="work", type="agent"), NodeBase(id="gate", type="gate", config={"on_fail": "retry", "max_retries": 1}), NodeBase(id="done", type="agent")]
    edges = [EdgeSpec(source="work", target="gate"), EdgeSpec(source="gate", target="work", kind="retry"), EdgeSpec(source="gate", target="done")]
    workflow = spec(nodes, edges)
    def execute(node, state, inputs):
        calls.append(node.id)
        if node.id == "gate":
            return {"retry_requested": True, "max_retries": 1} if calls.count("gate") == 1 else {"passed": True}
        return {"writes": {node.id: 1}}
    original_save = store.save
    crashed = {"value": False}
    def crash_once(run_id, snapshot):
        original_save(run_id, snapshot)
        if not crashed["value"] and snapshot.get("forced_ready"):
            crashed["value"] = True
            raise RuntimeError("crash after retry checkpoint")
    store.save = crash_once
    with pytest.raises(RuntimeError):
        await Runner(workflow, store, execute).run(run_id="retry-crash")
    store.save = original_save
    resumed = await Runner(workflow, store, execute).run(run_id="retry-crash")
    assert resumed.status == "completed"
    assert calls[:2] == ["work", "gate"]
    assert calls.count("work") == 2


@pytest.mark.asyncio
async def test_stopped_child_workflow_propagates_budget_exceeded():
    child = WorkflowSpec(name="child-stop", entry="one", nodes=[NodeBase(id="one", type="agent")], budget=BudgetSpec(max_steps=1))
    parent = WorkflowSpec(name="parent-stop", entry="child", nodes=[NodeBase(id="child", type="subworkflow", config={"spec_ref": child.model_dump()})])
    result = await Runner(parent, executor=lambda *args: {"usage": {"steps": 2}}).run()
    assert result.status == "stopped"
    assert any(event["kind"] == "budget_exceeded" for event in result.events)

@pytest.mark.asyncio
async def test_gate_retry_edge_rewinds_to_target_and_respects_limit():
    calls = []
    nodes = [NodeBase(id="work", type="agent"),
             NodeBase(id="gate", type="gate", config={"checks": [{"expr": False}], "on_fail": "retry", "max_retries": 2, "fallback": {"safe": True}}),
             NodeBase(id="done", type="rule", config={"expr": True})]
    edges = [EdgeSpec(source="work", target="gate"), EdgeSpec(source="gate", target="work", kind="retry"), EdgeSpec(source="gate", target="done")]
    def execute(node, state, inputs):
        calls.append(node.id)
        if node.id == "work":
            return {"ok": True}
        if node.id == "gate":
            return {"retry_requested": True, "max_retries": 2, "fallback": {"safe": True}}
        return {}
    result = await Runner(spec(nodes, edges), executor=execute).run()
    assert result.status == "completed"
    assert calls == ["work", "gate", "work", "gate", "work", "gate", "done"]
    assert result.outputs["gate"] == {"safe": True}
    assert [event["attempt"] for event in result.events if event["kind"] == "node_retry"] == [1, 2]

@pytest.mark.asyncio
async def test_skipped_node_propagates_completion_to_downstream():
    nodes = [NodeBase(id="skip", type="rule", when="False"),
             NodeBase(id="next", type="rule", config={"expr": True})]
    result = await Runner(spec(nodes, [EdgeSpec(source="skip", target="next")])).run()
    assert result.status == "completed"
    assert result.outputs["skip"] == {"skipped": True}
    assert result.outputs["next"]["value"] is True
    assert any(event["kind"] == "node_skipped" and event["node_id"] == "skip" for event in result.events)

@pytest.mark.asyncio
async def test_loop_budget_declared_and_subworkflow_frame():
    child = spec([NodeBase(id="child", type="rule", config={"expr": "True"})])
    nodes = [NodeBase(id="loop", type="loop", config={"max_rounds": 2, "body": {}}),
             NodeBase(id="sub", type="subworkflow", config={"spec_ref": child.model_dump()})]
    result = await Runner(spec(nodes, [EdgeSpec(source="loop", target="sub")] )).run()
    assert result.status == "completed"
    assert result.outputs["loop"]["rounds"] == 2
    assert result.outputs["sub"]["status"] == "completed"

@pytest.mark.asyncio
async def test_rule_branch_and_gate_are_structured():
    nodes = [NodeBase(id="rule", type="rule", config={"expr": "state.value > 1"}),
             NodeBase(id="gate", type="gate", config={"checks": [{"expr": "state.value == 2"}]})]
    result = await Runner(spec(nodes, [EdgeSpec(source="rule", target="gate")])).run({"value": 2})
    assert result.status == "completed"
    assert result.outputs["rule"]["value"] is True
    assert result.outputs["gate"]["passed"] is True

@pytest.mark.asyncio
async def test_checkpoint_crash_resume_does_not_repeat_completed_node():
    calls = []
    nodes = [NodeBase(id="first", type="agent"), NodeBase(id="second", type="agent")]
    store = MemoryCheckpointStore()
    def crashing(node, state, inputs):
        calls.append(node.id)
        if node.id == "second" and calls.count("second") == 1: raise RuntimeError("simulated crash")
        return {"writes": {node.id: 1}, "output": {"ok": True}}
    runner = Runner(spec(nodes, [EdgeSpec(source="first", target="second")]), store, crashing)
    with pytest.raises(RuntimeError): await runner.run(run_id="crash")
    result = await runner.run(run_id="crash")
    assert calls == ["first", "second", "second"]
    assert result.state == {"first": 1, "second": 1}

@pytest.mark.asyncio
async def test_replay_is_identical():
    nodes = [NodeBase(id="a", type="agent", config={"result": {"writes": {"x": 3}}})]
    result = await Runner(spec(nodes)).run()
    replay = await Runner(spec(nodes)).replay(result.events)
    assert replay.state == result.state
    assert replay.canonical_hash == result.canonical_hash

@pytest.mark.asyncio
async def test_budget_excess_is_structured_stop():
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent")]
    result = await Runner(spec(nodes, [EdgeSpec(source="a", target="b")], BudgetSpec(max_steps=1))).run()
    assert result.status == "stopped"
    assert result.stop_reason == "budget exceeded: steps"

@pytest.mark.asyncio
async def test_registered_llm_agent_and_skill_execute():
    async def skill_fn(value="ok"):
        return {"writes": {"skill": value}}

    agent_impl = simple_agent(model=ScriptedModel(["agent output"]))
    from loom.core import Tool
    registry = __import__("loom.workflow.registry", fromlist=["Registry"]).Registry()
    registry.register("model", kind="llm", value=ScriptedModel(["llm output"]))
    registry.register("worker", kind="agent", value=agent_impl)
    registry.register("lookup", kind="tool", value=Tool("lookup", "", skill_fn))
    nodes = [NodeBase(id="l", type="llm", config={"model": {"name": "model"}}),
             NodeBase(id="a", type="agent", config={"preset": "worker", "task": "go"}),
             NodeBase(id="s", type="skill", config={"tool": "lookup", "args": {"value": "yes"}})]
    result = await Runner(spec(nodes, [EdgeSpec(source="l", target="a"), EdgeSpec(source="a", target="s")]), registry=registry).run()
    assert result.status == "completed"
    assert result.outputs["l"]["text"] == "llm output"
    assert result.outputs["a"]["text"] == "agent output"
    assert result.state["skill"] == "yes"


@pytest.mark.asyncio
async def test_human_pause_resumes_across_runner_instances(tmp_path):
    store = FileCheckpointStore(tmp_path)
    workflow = spec([NodeBase(id="ask", type="human", config={"prompt": "approve"}),
                     NodeBase(id="done", type="rule", config={"expr": "True"})],
                    [EdgeSpec(source="ask", target="done")])
    paused = await Runner(workflow, store).run(run_id="human")
    assert paused.status == "paused"
    resumed = await Runner(workflow, store).run({"human_response": {"approved": True}}, run_id="human")
    assert resumed.status == "completed"
    assert resumed.state["approved"] is True


@pytest.mark.asyncio
async def test_file_checkpoint_round_trip(tmp_path):
    nodes = [NodeBase(id="a", type="agent", config={"result": {"writes": {"x": 1}}})]
    result = await Runner(spec(nodes), FileCheckpointStore(tmp_path)).run(run_id="one")
    assert result.status == "completed"
    assert (tmp_path / "one.jsonl").exists()

def _child_stop_parent():
    child = WorkflowSpec(name="child", entry="one",
                         nodes=[NodeBase(id="one", type="agent", config={"result": {"writes": {"one": 1}}}),
                                NodeBase(id="two", type="agent", config={"result": {"writes": {"two": 1}}})],
                         edges=[EdgeSpec(source="one", target="two")], budget=BudgetSpec(max_steps=1))
    return WorkflowSpec(name="parent", entry="sub",
                        nodes=[NodeBase(id="sub", type="subworkflow", budget=BudgetSpec(max_steps=1),
                                        config={"spec_ref": child.model_dump()})],
                        budget=BudgetSpec(max_steps=6))

@pytest.mark.asyncio
async def test_child_budget_override_resume_completes_without_double_counting():
    store = MemoryCheckpointStore()
    parent = _child_stop_parent()
    first = await Runner(parent, store).run(run_id="p")
    assert first.status == "stopped"
    assert first.budget["used"] == {"steps": 1}
    # Resume without re-authorization: still stopped, ledger must not grow.
    again = await Runner(parent, store).run(run_id="p")
    assert again.status == "stopped"
    assert again.budget["used"] == {"steps": 1}
    # budget_override is a tree-wide re-authorization ceiling: it must reach
    # the child envelope, finish the child, and settle only the delta.
    resumed = await Runner(parent, store).run(run_id="p", budget_override=BudgetSpec(max_steps=6))
    assert resumed.status == "completed"
    assert resumed.outputs["sub"]["state"] == {"one": 1, "two": 1}
    # Parent step (1) + child actual (2); nothing left reserved.
    assert resumed.budget["used"] == {"steps": 3}
    assert resumed.budget["reserved"] == {}
    child_events = store.load("sub:p:sub")["events"]
    completed = [e["activation_id"] for e in child_events if e.get("kind") == "node_completed"]
    assert completed == ["one", "two"]

@pytest.mark.asyncio
async def test_retry_restarts_already_completed_downstream():
    calls = []
    nodes = [NodeBase(id="work", type="agent"), NodeBase(id="down", type="agent"),
             NodeBase(id="gate", type="gate", config={"on_fail": "retry", "max_retries": 1})]
    edges = [EdgeSpec(source="work", target="down"), EdgeSpec(source="down", target="gate"),
             EdgeSpec(source="gate", target="work", kind="retry")]
    def execute(node, state, inputs):
        calls.append(node.id)
        if node.id == "gate":
            return {"retry_requested": True, "max_retries": 1} if calls.count("gate") == 1 else {"passed": True}
        return {"writes": {node.id: calls.count(node.id)}}
    result = await Runner(spec(nodes, edges), MemoryCheckpointStore(), execute).run(run_id="retry-down")
    assert result.status == "completed"
    assert calls == ["work", "down", "gate", "work", "down", "gate"]


# --- M3: Real step / breakpoint semantics ---

@pytest.mark.asyncio
async def test_step_after_executes_exactly_one_activation():
    """stop_after=1 runs exactly one node activation then pauses."""
    calls = []
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent"), NodeBase(id="c", type="agent")]
    edges = [EdgeSpec(source="a", target="b"), EdgeSpec(source="b", target="c")]
    def tracking(node, state, inputs):
        calls.append(node.id)
        return {"writes": {node.id: 1}, "output": {"ok": True}}
    store = MemoryCheckpointStore()
    runner = Runner(spec(nodes, edges), store, tracking)
    # Step 1: execute only 'a'
    r1 = await runner.run(run_id="step", stop_after=1)
    assert r1.status == "stepped"
    assert calls == ["a"]
    assert len([e for e in r1.events if e["kind"] == "node_completed"]) == 1
    # Step 2: resume and execute only 'b'
    r2 = await runner.run(run_id="step", stop_after=1)
    assert r2.status == "stepped"
    assert calls == ["a", "b"]
    # Step 3: resume and execute 'c' — last node, should complete
    r3 = await runner.run(run_id="step", stop_after=1)
    assert r3.status == "completed"
    assert calls == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_stop_nodes_pauses_before_target_node():
    """stop_nodes={'b'} runs 'a' then pauses before executing 'b'."""
    calls = []
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent"), NodeBase(id="c", type="agent")]
    edges = [EdgeSpec(source="a", target="b"), EdgeSpec(source="b", target="c")]
    def tracking(node, state, inputs):
        calls.append(node.id)
        return {"writes": {node.id: 1}, "output": {"ok": True}}
    store = MemoryCheckpointStore()
    runner = Runner(spec(nodes, edges), store, tracking)
    r1 = await runner.run(run_id="bp", stop_nodes={"b"})
    assert r1.status == "breakpoint"
    assert calls == ["a"]
    assert r1.stop_reason == "breakpoint:b"
    # Resume without breakpoints: should run b and c to completion
    r2 = await runner.run(run_id="bp")
    assert r2.status == "completed"
    assert calls == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_breakpoint_resume_does_not_rerun_completed_nodes():
    """After breakpoint pause, resume must not re-execute already-done nodes."""
    calls = []
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent")]
    edges = [EdgeSpec(source="a", target="b")]
    def tracking(node, state, inputs):
        calls.append(node.id)
        return {"writes": {node.id: 1}, "output": {"ok": True}}
    store = MemoryCheckpointStore()
    runner = Runner(spec(nodes, edges), store, tracking)
    r1 = await runner.run(run_id="bp2", stop_nodes={"b"})
    assert r1.status == "breakpoint"
    assert calls == ["a"]
    r2 = await runner.run(run_id="bp2")
    assert r2.status == "completed"
    assert calls == ["a", "b"]  # 'a' NOT re-executed


@pytest.mark.asyncio
async def test_step_past_breakpoint_does_not_loop():
    """After breakpoint pause on node X, step with skip_breakpoint_once=X
    must execute X and advance, not re-hit the same breakpoint."""
    calls = []
    nodes = [NodeBase(id="a", type="agent"), NodeBase(id="b", type="agent"), NodeBase(id="c", type="agent")]
    edges = [EdgeSpec(source="a", target="b"), EdgeSpec(source="b", target="c")]
    def tracking(node, state, inputs):
        calls.append(node.id)
        return {"writes": {node.id: 1}, "output": {"ok": True}}
    store = MemoryCheckpointStore()
    runner = Runner(spec(nodes, edges), store, tracking)
    # Run until breakpoint on b
    r1 = await runner.run(run_id="bploop", stop_after=1, stop_nodes={"b"})
    assert r1.status == "stepped"
    assert calls == ["a"]
    # Step: should hit breakpoint on b
    r2 = await runner.run(run_id="bploop", stop_after=1, stop_nodes={"b"})
    assert r2.status == "breakpoint"
    assert calls == ["a"]  # b not executed yet
    # Step past breakpoint: skip_breakpoint_once=b lets b execute
    r3 = await runner.run(run_id="bploop", stop_after=1, stop_nodes={"b"},
                          skip_breakpoint_once="b")
    assert r3.status == "stepped"
    assert calls == ["a", "b"]
    # Next step: c is not in breakpoints, executes normally
    r4 = await runner.run(run_id="bploop", stop_after=1, stop_nodes={"b"})
    assert r4.status == "completed"
    assert calls == ["a", "b", "c"]


# --- M3 rework: real journal inputs ---

@pytest.mark.asyncio
async def test_node_completed_event_contains_resolved_mapped_inputs():
    """Runner must record resolved mapped inputs in node_completed journal events.

    When a node declares inputs via ValueRef (e.g. $state, $node), the Runner
    resolves them before execution. The resulting node_completed event must
    carry those resolved values under an 'inputs' key so that front-end cursor
    replay can display per-node input data without fabricating events.
    """
    from loom.workflow import ConstRef, NodeRef, StateRef

    nodes = [
        NodeBase(id="producer", type="agent"),
        NodeBase(
            id="consumer",
            type="agent",
            inputs={
                "from_state": StateRef.model_validate({"$state": "x"}),
                "literal": ConstRef.model_validate({"$const": 42}),
                "from_node": NodeRef.model_validate({"$node": "producer"}),
            },
        ),
    ]
    edges = [EdgeSpec(source="producer", target="consumer")]

    def executor(node, state, inputs):
        if node.id == "producer":
            return {"writes": {"x": 10}, "output": {"produced": True}}
        return {"ok": True}

    result = await Runner(spec(nodes, edges), executor=executor).run()
    assert result.status == "completed"

    # Find the node_completed event for consumer
    consumer_events = [e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "consumer"]
    assert len(consumer_events) == 1
    event = consumer_events[0]

    # The event MUST contain resolved inputs — not fabricated ones
    assert "inputs" in event, "node_completed event must carry resolved mapped inputs"
    assert event["inputs"]["from_state"] == 10
    assert event["inputs"]["literal"] == 42
    assert event["inputs"]["from_node"] == {"produced": True}


@pytest.mark.asyncio
async def test_node_without_mapped_inputs_has_empty_inputs_in_journal():
    """Nodes with no inputs mapping should still have an inputs key (empty dict)."""
    nodes = [NodeBase(id="simple", type="agent")]

    def executor(node, state, inputs):
        return {"ok": True}

    result = await Runner(spec(nodes), executor=executor).run()
    assert result.status == "completed"
    completed = [e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "simple"]
    assert len(completed) == 1
    assert "inputs" in completed[0]
    assert completed[0]["inputs"] == {}


@pytest.mark.asyncio
async def test_terminal_node_records_resolved_inputs_in_journal():
    """When a node fails with terminal error, its resolved inputs must still be recorded."""
    from loom.workflow import ConstRef, StateRef

    nodes = [
        NodeBase(id="setup", type="agent"),
        NodeBase(
            id="failing",
            type="agent",
            inputs={
                "value": StateRef.model_validate({"$state": "x"}),
                "flag": ConstRef.model_validate({"$const": True}),
            },
        ),
    ]
    edges = [EdgeSpec(source="setup", target="failing")]

    def executor(node, state, inputs):
        if node.id == "setup":
            return {"writes": {"x": 99}, "output": {"ok": True}}
        return {"error": {"code": "boom"}, "terminal": True}

    result = await Runner(spec(nodes, edges), executor=executor).run()
    assert result.status == "failed"

    failing_events = [e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "failing"]
    assert len(failing_events) == 1
    event = failing_events[0]
    assert "inputs" in event, "terminal node_completed must carry resolved inputs"
    assert event["inputs"]["value"] == 99
    assert event["inputs"]["flag"] is True


# --- A subworkflow child is a full Runner run (runner.py: Runner(child).run).
# It must inherit the parent Registry, exactly like the fork/resume path does;
# otherwise parent-registered capabilities are unregistered (or silently no-op
# when their name collides with a default stub) inside every nested child.

class _RecModel:
    def __init__(self, log):
        self.log = log

    async def complete(self, request):
        self.log.append("model")
        yield ModelEvent(kind="text", text="llm output")


class _RecAgent:
    def __init__(self, log):
        self.log = log

    async def run(self, task):
        self.log.append("agent")
        return SimpleNamespace(output="agent output")


class _RecTool:
    def __init__(self, log):
        self.log = log

    def call(self, **kwargs):
        self.log.append("tool")
        return {"writes": {"skill": "yes"}}


def _recording_registry(model_name="model"):
    log = []
    registry = Registry()
    registry.register(model_name, kind="llm", value=_RecModel(log))
    registry.register("worker", kind="agent", value=_RecAgent(log))
    registry.register("lookup", kind="tool", value=_RecTool(log))
    return registry, log


def _recording_leaf(model_name="model"):
    nodes = [NodeBase(id="l", type="llm", config={"model": {"name": model_name}}),
             NodeBase(id="a", type="agent", config={"preset": "worker", "task": "go"}),
             NodeBase(id="s", type="skill", config={"tool": "lookup", "args": {"value": "yes"}})]
    return spec(nodes, [EdgeSpec(source="l", target="a"), EdgeSpec(source="a", target="s")],
                budget=BudgetSpec(max_steps=100))


def _wrap_subworkflow(inner):
    return WorkflowSpec(name="parent", entry="s", budget=BudgetSpec(max_steps=100),
                        nodes=[NodeBase(id="s", type="subworkflow",
                                        config={"spec_ref": inner.model_dump()})])


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2, 3])
async def test_subworkflow_child_inherits_parent_registry(depth):
    registry, log = _recording_registry()
    parent = _recording_leaf()
    for _ in range(depth):
        parent = _wrap_subworkflow(parent)
    result = await Runner(parent, registry=registry).run()
    assert result.status == "completed"
    # Each parent-registered capability is resolved and really called once inside
    # the nested child; a fresh stub registry would leave the log empty.
    assert log == ["model", "agent", "tool"]
    assert not any(e.get("error", {}).get("code") == "unregistered_capability" for e in result.events)


@pytest.mark.asyncio
async def test_subworkflow_stub_collision_calls_real_model_not_noop():
    # A custom model registered under a default stub name ("scripted") must still
    # be called in the child; before the fix the child got the no-op stub and
    # completed with zero model calls (silent no-op).
    registry, log = _recording_registry(model_name="scripted")
    leaf = spec([NodeBase(id="l", type="llm", config={"model": {"name": "scripted"}})])
    result = await Runner(_wrap_subworkflow(leaf), registry=registry).run()
    assert result.status == "completed"
    assert result.outputs["s"]["error"] is None
    assert log == ["model"]


@pytest.mark.asyncio
async def test_top_level_registered_capabilities_still_execute():
    registry, log = _recording_registry()
    result = await Runner(_recording_leaf(), registry=registry).run()
    assert result.status == "completed"
    assert log == ["model", "agent", "tool"]


@pytest.mark.asyncio
async def test_fork_run_preserves_custom_registry():
    # The fork/resume path (runner.py:532) already forwards self.registry; guard
    # that it keeps resolving parent-registered capabilities.
    registry, log = _recording_registry()
    result = await Runner(_recording_leaf(), registry=registry).fork_run([], run_id="fork")
    assert result.status == "completed"
    assert log == ["model", "agent", "tool"]


@pytest.mark.asyncio
async def test_fork_run_subworkflow_inherits_registry():
    registry, log = _recording_registry()
    parent = _wrap_subworkflow(_recording_leaf())
    result = await Runner(parent, registry=registry).fork_run([], run_id="fork")
    assert result.status == "completed"
    assert log == ["model", "agent", "tool"]


# --- An agent node's task is a ValueRef (AgentConfig.task). Every schema-legal
# literal/reference shape must resolve at execution time, not crash. The old
# path only special-cased $state and passed any other dict to state.get(...) as
# a key, raising TypeError: unhashable type: 'dict' for $const/$template/$node/
# $artifact. Resolution must use the shared resolve_ref, like node.inputs does.

class _TaskAgent:
    def __init__(self):
        self.tasks = []

    async def run(self, task):
        self.tasks.append(task)
        return SimpleNamespace(output="done")


def _task_registry():
    agent = _TaskAgent()
    registry = Registry()
    registry.register("worker", kind="agent", value=agent)
    return registry, agent


def _agent_task_spec(task, state=None):
    return spec([NodeBase(id="a", type="agent", config={"preset": "worker", "task": task})],
                budget=BudgetSpec(max_steps=20), state=state or {})


@pytest.mark.asyncio
async def test_agent_task_const_string_resolves():
    registry, agent = _task_registry()
    result = await Runner(_agent_task_spec({"$const": "hello"}), registry=registry).run()
    assert result.status == "completed"
    assert agent.tasks == ["hello"]
    assert result.outputs["a"]["text"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("const", [42, True, {"k": "v"}, [1, 2]])
async def test_agent_task_const_non_string_resolves(const):
    registry, agent = _task_registry()
    result = await Runner(_agent_task_spec({"$const": const}), registry=registry).run()
    assert result.status == "completed"
    assert agent.tasks == [str(const)]


@pytest.mark.asyncio
async def test_agent_task_template_renders():
    # A $template task must resolve AND render its {{...}} placeholders (the
    # resolve_ref regex defect that left them unrendered is fixed this round).
    registry, agent = _task_registry()
    task_spec = _agent_task_spec({"$template": "do {{state.topic}}"},
                                 state={"topic": {"type": "string"}})
    result = await Runner(task_spec, registry=registry).run({"topic": "world"})
    assert result.status == "completed"
    assert agent.tasks == ["do world"]


@pytest.mark.asyncio
async def test_agent_task_state_ref_still_resolves():
    registry, agent = _task_registry()
    task_spec = _agent_task_spec({"$state": "topic"}, state={"topic": {"type": "string"}})
    result = await Runner(task_spec, registry=registry).run({"topic": "hello"})
    assert result.status == "completed"
    assert agent.tasks == ["hello"]


@pytest.mark.asyncio
async def test_agent_task_node_ref_resolves():
    registry, agent = _task_registry()
    registry.register("model", kind="llm", value=ScriptedModel(["produced"]))
    nodes = [NodeBase(id="producer", type="llm", config={"model": {"name": "model"}}),
             NodeBase(id="a", type="agent",
                      config={"preset": "worker", "task": {"$node": "producer", "path": "text"}})]
    task_spec = spec(nodes, [EdgeSpec(source="producer", target="a")], budget=BudgetSpec(max_steps=20))
    result = await Runner(task_spec, registry=registry).run()
    assert result.status == "completed"
    assert agent.tasks == ["produced"]


@pytest.mark.asyncio
async def test_agent_task_artifact_ref_does_not_crash():
    registry, agent = _task_registry()
    result = await Runner(_agent_task_spec({"$artifact": "x"}), registry=registry).run()
    assert result.status == "completed"
    assert len(agent.tasks) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2, 3])
async def test_agent_task_const_in_nested_subworkflow(depth):
    # PR #8 made the child inherit the parent Registry; the $const task must also
    # resolve inside every nested child, not crash on the inherited path.
    registry, agent = _task_registry()
    inner = _agent_task_spec({"$const": "hello"})
    parent = inner
    for _ in range(depth):
        parent = _wrap_subworkflow(parent)
    result = await Runner(parent, registry=registry).run()
    assert result.status == "completed"
    assert agent.tasks == ["hello"]


@pytest.mark.asyncio
async def test_node_inputs_template_renders():
    # A $template mapped as a node input must render before execution and be
    # recorded resolved in the journal (state. and inputs. namespaces).
    nodes = [NodeBase(id="a", type="agent",
                      inputs={"prompt": {"$template": "analyze {{state.topic}} limit {{inputs.limit}}"}})]
    result = await Runner(spec(nodes, budget=BudgetSpec(max_steps=20))).run({"topic": "world", "limit": 20})
    assert result.status == "completed"
    event = next(e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "a")
    assert event["inputs"]["prompt"] == "analyze world limit 20"


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2, 3])
async def test_agent_task_template_renders_in_nested_subworkflow(depth):
    registry, agent = _task_registry()
    inner = _agent_task_spec({"$template": "do {{state.topic}}"}, state={"topic": {"type": "string"}})
    parent = inner
    for _ in range(depth):
        parent = _wrap_subworkflow(parent)
    result = await Runner(parent, registry=registry).run({"topic": "world"})
    assert result.status == "completed"
    assert agent.tasks == ["do world"]


@pytest.mark.asyncio
async def test_agent_task_json_filter_renders():
    registry, agent = _task_registry()
    spec = _agent_task_spec({"$template": "data={{state.obj | json}}"},
                            state={"obj": {"type": "object"}})
    result = await Runner(spec, registry=registry).run({"obj": {"b": 2, "a": 1}})
    assert result.status == "completed"
    assert agent.tasks == ['data={"a": 1, "b": 2}']


@pytest.mark.asyncio
async def test_node_inputs_json_filter_renders():
    async def executor(node, inputs, state):
        return {"ok": True}

    spec = WorkflowSpec(
        name="inputs-json", entry="n", state={"obj": {"type": "object"}},
        nodes=[NodeBase(id="n", type="tool", inputs={"payload": {"$template": "{{state.obj | json}}"}},
                        outputs={"ok": "ok"}, config={"tool": "t"})],
    )
    result = await Runner(spec, executor=executor).run({"obj": {"k": "世界"}})
    assert result.status == "completed"
    event = next(e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "n")
    assert event["inputs"]["payload"] == '{"k": "世界"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2, 3])
async def test_agent_task_json_filter_in_nested_subworkflow(depth):
    registry, agent = _task_registry()
    inner = _agent_task_spec({"$template": "data={{state.obj | json}}"}, state={"obj": {"type": "object"}})
    parent = inner
    for _ in range(depth):
        parent = _wrap_subworkflow(parent)
    result = await Runner(parent, registry=registry).run({"obj": {"a": 1}})
    assert result.status == "completed"
    assert agent.tasks == ['data={"a": 1}']


@pytest.mark.asyncio
async def test_agent_task_unknown_filter_fails_loudly():
    registry, agent = _task_registry()
    spec = _agent_task_spec({"$template": "data={{state.obj | bogus}}"}, state={"obj": {"type": "object"}})
    result = await Runner(spec, registry=registry).run({"obj": {"a": 1}})
    assert result.status == "failed"
    assert result.stop_reason["type"] == "ValueError"
    assert "unknown template filter" in result.stop_reason["message"]
    assert agent.tasks == []  # never invoked with a silently-empty task


@pytest.mark.asyncio
async def test_agent_task_escaped_braces_literal():
    registry, agent = _task_registry()
    spec = _agent_task_spec({"$template": r"\{{state.x}}"}, state={"x": {"type": "string"}})
    result = await Runner(spec, registry=registry).run({"x": "VAL"})
    assert result.status == "completed"
    assert agent.tasks == ["{{state.x}}"]


@pytest.mark.asyncio
async def test_node_inputs_escaped_braces_literal():
    async def executor(node, inputs, state):
        return {"ok": True}

    spec = WorkflowSpec(
        name="inputs-escape", entry="n", state={"x": {"type": "string"}},
        nodes=[NodeBase(id="n", type="tool", inputs={"payload": {"$template": r"\{{state.x}}"}},
                        outputs={"ok": "ok"}, config={"tool": "t"})],
    )
    result = await Runner(spec, executor=executor).run({"x": "VAL"})
    assert result.status == "completed"
    event = next(e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "n")
    assert event["inputs"]["payload"] == "{{state.x}}"


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2, 3])
async def test_agent_task_escaped_braces_in_nested_subworkflow(depth):
    registry, agent = _task_registry()
    inner = _agent_task_spec({"$template": r"\{{state.x}}"}, state={"x": {"type": "string"}})
    parent = inner
    for _ in range(depth):
        parent = _wrap_subworkflow(parent)
    result = await Runner(parent, registry=registry).run({"x": "VAL"})
    assert result.status == "completed"
    assert agent.tasks == ["{{state.x}}"]


@pytest.mark.asyncio
async def test_inputs_namespace_is_run_level_not_sibling_mapped():
    # Characterization (design §6.1/§6.3): {{inputs.limit}} reads the run-level
    # input contract, NOT the node's sibling mapped input limit=$const 20.
    async def executor(node, inputs, state):
        return {"ok": True}

    spec = WorkflowSpec(
        name="inputs-ns", entry="n",
        state={"limit": {"type": "integer"}, "topic": {"type": "string"}},
        nodes=[NodeBase(id="n", type="tool",
                        inputs={"limit": {"$const": 20},
                                "prompt": {"$template": "limit={{inputs.limit}} topic={{state.topic}}"}},
                        outputs={"ok": "ok"}, config={"tool": "t"})],
    )
    result = await Runner(spec, executor=executor).run({"limit": 99, "topic": "world"})
    assert result.status == "completed"
    ev = next(e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "n")
    assert ev["inputs"]["limit"] == 20          # sibling mapped input resolves normally
    assert ev["inputs"]["prompt"] == "limit=99 topic=world"  # {{inputs.limit}} = run-level 99, not 20


@pytest.mark.asyncio
async def test_inputs_namespace_sibling_not_visible_without_run_level():
    async def executor(node, inputs, state):
        return {"ok": True}

    spec = WorkflowSpec(
        name="inputs-ns2", entry="n", state={"topic": {"type": "string"}},
        nodes=[NodeBase(id="n", type="tool",
                        inputs={"limit": {"$const": 20},
                                "prompt": {"$template": "limit={{inputs.limit}}"}},
                        outputs={"ok": "ok"}, config={"tool": "t"})],
    )
    result = await Runner(spec, executor=executor).run({"topic": "world"})
    assert result.status == "completed"
    ev = next(e for e in result.events if e.get("kind") == "node_completed" and e.get("activation_id") == "n")
    assert ev["inputs"]["prompt"] == "limit="   # sibling 20 not a template namespace; missing -> ""
