"""Declarative loop bodies execute as isolated subgraphs (IR design §5.3/§6.5/§9.6).

The loop container re-runs its body subgraph each round, carries only the
declared ``carry`` fields across rounds, evaluates ``until`` at the end of each
round, rolls child budget usage into the parent ledger, and propagates child
failures. Invalid body shapes fail closed instead of silently succeeding.
"""
import pytest

from loom.workflow import (
    BudgetSpec,
    NodeBase,
    Runner,
    WorkflowSpec,
)
from loom.workflow.registry import Registry
from loom.workflow.spec import StateField


def counter_child():
    """One-round subgraph: n <- n + 1 via a registered tool."""
    return WorkflowSpec(
        name="counter-body",
        entry="inc",
        state={"n": StateField(type="int")},
        nodes=[NodeBase(id="inc", type="skill", config={"tool": "inc"}, writes=["n"])],
        budget=BudgetSpec(max_steps=1),
    )


def counter_registry():
    registry = Registry()
    registry.register("inc", kind="tool",
                      value=lambda state, inputs, node: {"writes": {"n": state.get("n", 0) + 1}})
    return registry


def loop_parent(config, *, state=None, budget=None, writes=None):
    return WorkflowSpec(
        name="loop-parent",
        entry="loop",
        state=state if state is not None else {"n": StateField(type="int")},
        budget=budget,
        nodes=[NodeBase(id="loop", type="loop", config=config, writes=writes or [])],
    )


def body_dump():
    return counter_child().model_dump(mode="json", by_alias=True)


@pytest.mark.asyncio
async def test_declarative_loop_body_executes_and_carries_state():
    parent = loop_parent({"max_rounds": 3, "body": body_dump(), "carry": ["n"]},
                         budget=BudgetSpec(max_steps=10), writes=["n"])
    result = await Runner(parent, registry=counter_registry()).run()
    assert result.status == "completed"
    assert result.outputs["loop"]["rounds"] == 3
    assert result.state["n"] == 3
    # Child rounds really executed: one child-scope envelope reservation per round.
    child_reserves = [e for e in result.events
                      if e["kind"] == "budget_reserved" and e.get("scope") == "child"]
    assert len(child_reserves) == 3
    # Ledger terminal values: loop node step + three child steps, nothing reserved.
    assert result.budget["used"]["steps"] == 4
    assert result.budget["reserved"] == {}


@pytest.mark.asyncio
async def test_loop_body_non_carry_fields_stay_in_child_frame():
    child = WorkflowSpec(
        name="private-body", entry="w",
        state={"private": StateField(type="int")},
        nodes=[NodeBase(id="w", type="skill", config={"tool": "setprivate"}, writes=["private"])],
        budget=BudgetSpec(max_steps=1),
    )
    registry = Registry()
    registry.register("setprivate", kind="tool",
                      value=lambda state, inputs, node: {"writes": {"private": 9}})
    parent = loop_parent({"max_rounds": 2, "body": child.model_dump(mode="json", by_alias=True),
                          "carry": []}, state={"n": StateField(type="int")})
    result = await Runner(parent, registry=registry).run()
    assert result.status == "completed"
    assert "private" not in result.state


@pytest.mark.asyncio
async def test_loop_body_until_stops_early():
    parent = loop_parent({"max_rounds": 5, "body": body_dump(), "carry": ["n"],
                          "until": "state.n >= 2"}, writes=["n"])
    result = await Runner(parent, registry=counter_registry()).run()
    assert result.status == "completed"
    assert result.outputs["loop"]["rounds"] == 2
    assert result.state["n"] == 2


@pytest.mark.asyncio
async def test_loop_body_child_failure_propagates():
    child = WorkflowSpec(
        name="boom-body", entry="boom",
        nodes=[NodeBase(id="boom", type="skill", config={"tool": "boom"})],
        budget=BudgetSpec(max_steps=1),
    )
    registry = Registry()
    registry.register("boom", kind="tool",
                      value=lambda state, inputs, node: {"error": {"code": "boom"}, "terminal": True})
    parent = loop_parent({"max_rounds": 3, "body": child.model_dump(mode="json", by_alias=True)})
    result = await Runner(parent, registry=registry).run()
    assert result.status == "failed"
    assert "boom" in str(result.stop_reason)


@pytest.mark.asyncio
async def test_loop_body_parent_budget_hard_stop_before_side_effect():
    parent = loop_parent({"max_rounds": 5, "body": body_dump(), "carry": ["n"]},
                         budget=BudgetSpec(max_steps=3), writes=["n"])
    result = await Runner(parent, registry=counter_registry()).run()
    assert result.status == "stopped"
    assert "steps" in str(result.stop_reason)
    # Two rounds settled (2 child steps); the third reservation was rejected
    # before any child work, and the loop node's own step was released.
    assert result.budget["used"]["steps"] == 2
    assert result.budget["reserved"] == {}
    child_reserves = [e for e in result.events
                      if e["kind"] == "budget_reserved" and e.get("scope") == "child"]
    assert len(child_reserves) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"not": "a spec"},
    [1, 2],
    "unregistered_body_name",
    42,
])
async def test_invalid_loop_body_shapes_fail_closed(body):
    parent = loop_parent({"max_rounds": 2, "body": body})
    result = await Runner(parent).run()
    assert result.status == "failed"
    assert result.stop_reason


@pytest.mark.asyncio
async def test_loop_body_invalid_child_spec_rejected_before_execution():
    bad = WorkflowSpec(name="bad-body", entry="x",
                       nodes=[NodeBase(id="x", type="totally_unknown_type")])
    parent = loop_parent({"max_rounds": 2, "body": bad.model_dump(mode="json", by_alias=True)})
    result = await Runner(parent).run()
    assert result.status == "failed"
    assert "node_type" in str(result.stop_reason)
    assert not any(e.get("scope") == "child" for e in result.events)


@pytest.mark.asyncio
async def test_callable_loop_body_still_supported():
    # Callable bodies are a runtime-only convenience: they cannot be serialized
    # into a canonical spec hash, so exercise the execution branch directly.
    from loom.workflow.state import build_state

    parent = loop_parent({"max_rounds": 3, "body": lambda state, rounds: {"n": rounds}},
                         writes=["n"])
    runner = Runner(parent)
    state = build_state(parent)
    value = await runner._execute(parent.nodes[0], state, {}, None)
    assert value["rounds"] == 3
    assert state.snapshot()["n"] == 3


@pytest.mark.asyncio
async def test_registered_workflow_body_executes():
    registry = counter_registry()
    registry.register("counter", kind="workflow", value=counter_child())
    parent = loop_parent({"max_rounds": 2, "body": "counter", "carry": ["n"]}, writes=["n"])
    result = await Runner(parent, registry=registry).run()
    assert result.status == "completed"
    assert result.state["n"] == 2


@pytest.mark.asyncio
async def test_empty_loop_body_counts_rounds():
    parent = loop_parent({"max_rounds": 2, "body": {}})
    result = await Runner(parent).run()
    assert result.status == "completed"
    assert result.outputs["loop"]["rounds"] == 2


def test_loop_carry_fields_must_be_declared_state():
    parent = loop_parent({"max_rounds": 2, "body": body_dump(), "carry": ["ghost"]})
    report = parent.validate()
    assert not report.valid
    assert any(i.code == "state_field" and "carry" in i.path for i in report.errors)


def test_loop_carry_must_respect_node_writes_declaration():
    parent = loop_parent({"max_rounds": 2, "body": body_dump(), "carry": ["n"]},
                         writes=["other"])
    parent.state["other"] = StateField(type="int")
    report = parent.validate()
    assert not report.valid
    assert any(i.code == "state_field" and "carry" in i.path for i in report.errors)
