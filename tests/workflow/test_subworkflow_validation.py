"""Nested subworkflow child specs get the same fail-closed boundary validation
as the parent (IR design §5.3/§9.6; spec/budget-semantics.md child envelopes).

A statically invalid or policy-disallowed child must be rejected even when the
parent's own structure is legal, at nesting depths 1/2/3, and the runner must
refuse to execute an invalid child. Valid nested children remain unaffected.
"""
import pytest

from loom.workflow import BudgetSpec, EdgeSpec, GateRejected, NodeBase, Runner, WorkflowSpec
from loom.workflow.governance import MutationPolicy, SpecBoundary, StructureLimits
from loom.workflow.journal import Journal


def wrap(child, name="wrapper"):
    # Declared budgets exercise the supported child-envelope path at every
    # nesting level (undeclared nested budgets are a separate pre-existing
    # limitation, out of scope for this validation fix).
    return WorkflowSpec(
        name=name, entry="s", budget=BudgetSpec(max_steps=10),
        nodes=[NodeBase(id="s", type="subworkflow", budget=BudgetSpec(max_steps=10),
                        config={"spec_ref": child.model_dump(mode="json", by_alias=True)})],
    )


def nested(child, depth):
    spec = child
    for i in range(depth):
        spec = wrap(spec, name=f"wrap{i}")
    return spec


def bad_leaf():
    return WorkflowSpec(name="bad-leaf", entry="x",
                        nodes=[NodeBase(id="x", type="totally_unknown_type")])


def good_leaf():
    return WorkflowSpec(name="good-leaf", entry="r", budget=BudgetSpec(max_steps=1),
                        nodes=[NodeBase(id="r", type="rule", config={"expr": "True"})])


def boundary(policy=None):
    return SpecBoundary(policy or MutationPolicy(), journal=Journal())


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_boundary_rejects_invalid_child_at_depth(depth):
    parent = nested(bad_leaf(), depth)
    report = parent.validate()
    assert not report.valid
    assert any(i.code == "node_type" and "spec_ref" in i.path for i in report.errors)
    check = boundary().check(parent, {})
    assert not check.valid
    assert "workflow:node_type" in check.errors


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_boundary_submit_rejects_invalid_child_before_execution(depth):
    parent = nested(bad_leaf(), depth)
    gate = boundary()
    with pytest.raises(GateRejected):
        gate.submit("cand", parent, {})
    # Rejection is journaled and no child envelope was ever reserved.
    assert any(e["kind"] == "candidate_rejected" for e in gate.journal.events)
    assert not any(e.get("scope") == "child" for e in gate.journal.events)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.asyncio
async def test_valid_nested_children_unaffected(depth):
    parent = nested(good_leaf(), depth)
    assert boundary().check(parent, {}).valid
    result = await Runner(parent).run()
    assert result.status == "completed"


def test_boundary_rejects_disallowed_child_node_type():
    child = WorkflowSpec(name="human-child", entry="h",
                         nodes=[NodeBase(id="h", type="human", config={"prompt": "approve?"})])
    policy = MutationPolicy(allowed_node_types=frozenset({"subworkflow", "rule"}))
    check = boundary(policy).check(wrap(child), {})
    assert not check.valid
    assert any(e.startswith("node_type:") and "human" in e for e in check.errors)


def test_boundary_rejects_oversized_child_tree():
    many = [NodeBase(id=f"n{i}", type="rule", config={"expr": "True"}) for i in range(20)]
    edges = [EdgeSpec(source=f"n{i}", target=f"n{i + 1}") for i in range(19)]
    big = WorkflowSpec(name="big-child", entry="n0", nodes=many, edges=edges)
    policy = MutationPolicy(limits=StructureLimits(max_nodes=12, max_edges=24))
    check = boundary(policy).check(wrap(big), {})
    assert not check.valid
    assert "limit:nodes" in check.errors


def test_boundary_counts_nodes_across_nesting():
    # Each individual spec is within max_nodes=12, but the tree total exceeds it.
    leaf = WorkflowSpec(name="leaf", entry="r",
                        nodes=[NodeBase(id=f"n{i}", type="rule", config={"expr": "True"})
                               for i in range(11)])
    parent = nested(leaf, 2)  # two wrapper nodes + 11 leaf nodes = 13 > 12
    policy = MutationPolicy(limits=StructureLimits(max_nodes=12))
    check = boundary(policy).check(parent, {})
    assert not check.valid
    assert "limit:nodes" in check.errors


def test_unparseable_child_dict_rejected():
    parent = WorkflowSpec(name="parent", entry="s",
                          nodes=[NodeBase(id="s", type="subworkflow",
                                          config={"spec_ref": {"not": "a spec"}})])
    report = parent.validate()
    assert not report.valid
    assert any(i.code == "node_config" and "spec_ref" in i.path for i in report.errors)
    assert not boundary().check(parent, {}).valid


def test_boundary_submit_rejects_unparseable_child():
    parent = WorkflowSpec(name="parent", entry="s",
                          nodes=[NodeBase(id="s", type="subworkflow",
                                          config={"spec_ref": {"not": "a spec"}})])
    gate = boundary()
    with pytest.raises(GateRejected):
        gate.submit("cand", parent, {})
    assert any(e["kind"] == "candidate_rejected" for e in gate.journal.events)
