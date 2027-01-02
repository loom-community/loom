"""Nested subworkflow budget roll-up (spec/budget-semantics.md: child envelopes
reserved before execution, actual child usage rolls up, unused released; unset
dimensions are unbounded).

An undeclared child budget is unbounded, so its rolled-up usage must be checked
against the parent's hard limit — not capped by the subworkflow activation's
single-step reservation. Declared and undeclared nesting must both complete at
depths 1/2/3, hard limits must still stop structurally, and state propagation is
unchanged.
"""
import pytest

from loom.workflow import BudgetSpec, EdgeSpec, NodeBase, Runner, WorkflowSpec


def leaf():
    return WorkflowSpec(name="leaf", entry="r",
                        nodes=[NodeBase(id="r", type="rule", config={"expr": "True"})])


def wrap(child, budget=None):
    return WorkflowSpec(name="wrap", entry="s", budget=budget,
                        nodes=[NodeBase(id="s", type="subworkflow", budget=budget,
                                        config={"spec_ref": child.model_dump(mode="json", by_alias=True)})])


def nested(depth, budget=None):
    spec = leaf()
    for _ in range(depth):
        spec = wrap(spec, budget)
    return spec


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.asyncio
async def test_undeclared_nested_completes(depth):
    result = await Runner(nested(depth)).run()
    assert result.status == "completed"
    # Each nesting level adds one activation step on top of the leaf's step.
    assert result.budget["used"]["steps"] == depth + 1
    assert result.budget["reserved"] == {}


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.asyncio
async def test_declared_nested_completes(depth):
    result = await Runner(nested(depth, BudgetSpec(max_steps=10))).run()
    assert result.status == "completed"
    assert result.budget["used"]["steps"] == depth + 1
    assert result.budget["reserved"] == {}


@pytest.mark.asyncio
async def test_mixed_declared_outer_undeclared_inner_completes():
    inner = nested(2)  # undeclared depth-2 subtree
    parent = wrap(inner, BudgetSpec(max_steps=10))
    result = await Runner(parent).run()
    assert result.status == "completed"
    assert result.budget["reserved"] == {}


@pytest.mark.asyncio
async def test_undeclared_child_exceeding_parent_hard_limit_stops():
    # depth-2 undeclared needs 3 steps; parent hard limit 2 must stop it.
    parent = nested(2)
    parent.budget = BudgetSpec(max_steps=2)
    result = await Runner(parent).run()
    assert result.status == "stopped"
    assert "steps" in result.stop_reason
    assert result.budget["reserved"] == {}
    assert any(e["kind"] == "budget_exceeded" for e in result.events)


@pytest.mark.asyncio
async def test_undeclared_nested_within_parent_limit_completes():
    parent = nested(2)
    parent.budget = BudgetSpec(max_steps=3)
    result = await Runner(parent).run()
    assert result.status == "completed"
    assert result.budget["used"]["steps"] == 3
    assert result.budget["reserved"] == {}


@pytest.mark.parametrize("budget", [None, BudgetSpec(max_steps=10)])
@pytest.mark.asyncio
async def test_parent_state_unaffected_by_budget_mode(budget):
    # A parent-side write before the subworkflow must survive identically
    # regardless of whether the nested child declares a budget.
    child = nested(2, budget)
    parent = WorkflowSpec(
        name="parent", entry="seed", budget=BudgetSpec(max_steps=20),
        state={"seed": {"type": "int"}},
        nodes=[NodeBase(id="seed", type="rule", config={"expr": "True"}, writes=["seed"]),
               NodeBase(id="s", type="subworkflow",
                        config={"spec_ref": child.model_dump(mode="json", by_alias=True)})],
        edges=[EdgeSpec(source="seed", target="s")],
    )
    result = await Runner(parent).run(inputs={})
    assert result.status == "completed"
    assert result.budget["reserved"] == {}
    # Child state stays isolated; the budget fix must not leak it into the parent.
    assert result.state == {}
