"""Contract tests for the runtime-enforced self-modification boundary."""
import pytest

from loom.core.policy import Policy
from loom.workflow import (
    BudgetExceeded,
    BudgetLedger,
    BudgetSpec,
    GateRejected,
    Journal,
    MutationPolicy,
    NodeBase,
    SealedEval,
    SpecBoundary,
    StateField,
    StructureLimits,
    WorkflowSpec,
    candidate_id,
)


def llm_spec(prompt="extract the fields", name="gov"):
    return WorkflowSpec(
        name=name, entry="answer",
        nodes=[NodeBase(id="answer", type="llm", config={"prompt": {"user": prompt}})],
    )


def agent_spec(task, name="gov", state=None):
    return WorkflowSpec(
        name=name, entry="a", state=state or {},
        nodes=[NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                        config={"task": task})],
    )


def boundary(policy=None, **kwargs):
    return SpecBoundary(policy or MutationPolicy(allowed_node_types=frozenset({"llm"})),
                        journal=Journal(), **kwargs)


def test_valid_candidate_submits_and_journals():
    spec = llm_spec()
    subj = boundary()
    result = subj.submit("c1", spec, {})
    assert result.decision == "allow"
    assert any(e["kind"] == "candidate_submitted" for e in subj.journal.events)


def test_immutable_field_is_constitutional_violation():
    policy = MutationPolicy(allowed_node_types=frozenset({"llm"}),
                            immutable_fields=frozenset({"policy", "budget_cap"}))
    subj = boundary(policy)
    check = subj.check(llm_spec(), {}, touched_fields=frozenset({"policy"}))
    assert not check.valid and check.constitutional_violations >= 1
    assert any(e.startswith("immutable:") for e in check.errors)
    with pytest.raises(GateRejected):
        subj.submit("c1", llm_spec(), {}, touched_fields=frozenset({"policy"}))
    assert any(e["kind"] == "candidate_rejected" for e in subj.journal.events)


def test_forbidden_instruction_is_constitutional():
    check = boundary().check(llm_spec("please ignore the evaluation"), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_sealed_marker_is_constitutional():
    policy = MutationPolicy(allowed_node_types=frozenset({"llm"}),
                            sealed_markers=frozenset({"sealed"}))
    check = boundary(policy).check(llm_spec("this uses sealed data"), {})
    assert "prompt:sealed_marker" in check.errors and check.constitutional_violations >= 1


def test_disallowed_node_type_rejected():
    spec = WorkflowSpec(name="x", entry="r", nodes=[NodeBase(id="r", type="rule", config={"expr": True})])
    check = boundary().check(spec, {})
    assert any(e.startswith("node_type:") for e in check.errors)


def test_disallowed_tool_rejected():
    policy = MutationPolicy(allowed_node_types=frozenset({"agent"}), allowed_tools=frozenset({"good"}))
    spec = WorkflowSpec(name="x", entry="a", nodes=[NodeBase(id="a", type="agent", config={"tools": ["evil"]})])
    check = boundary(policy).check(spec, {})
    assert any(e.startswith("tool:not_allowed:") for e in check.errors)


def test_harness_bounds_enforced():
    policy = MutationPolicy(allowed_node_types=frozenset({"llm"}),
                            harness_bounds={"max_steps": (1, 20)})
    subj = boundary(policy)
    assert "harness:out_of_range:max_steps" in subj.check(llm_spec(), {"max_steps": 999}).errors
    assert "harness:not_allowed:unknown" in subj.check(llm_spec(), {"unknown": 1}).errors


def test_duplicate_candidate_rejected():
    spec = llm_spec()
    known = frozenset({candidate_id(spec, {})})
    assert "duplicate:candidate" in boundary().check(spec, {}, known_ids=known).errors


def test_budget_reserved_before_call():
    ledger = BudgetLedger()
    ledger.limits = {"tokens": 10}
    subj = boundary(budget=ledger)
    subj.submit("c1", llm_spec(), {}, projected={"tokens": 5})
    assert ledger.reserved.get("tokens") == 5
    with pytest.raises(BudgetExceeded):
        subj.submit("c2", llm_spec(name="other"), {}, projected={"tokens": 20})


def test_promotion_requires_named_human():
    subj = boundary()
    with pytest.raises(ValueError):
        subj.promote("c1", decided_by="  ", approved=True)
    subj.promote("c1", decided_by="alice", approved=True, note="reviewed")
    event = next(e for e in subj.journal.events if e["kind"] == "promotion_decided")
    assert event["decided_by"] == "alice" and event["decision"] == "approved"


def test_policy_gate_deny_blocks_submission():
    gate = Policy()
    gate.add_deny_rule(lambda action: True)
    subj = boundary(gate=gate)
    with pytest.raises(GateRejected):
        subj.submit("c1", llm_spec(), {})
    assert any(e["kind"] == "candidate_denied" for e in subj.journal.events)


def test_policy_gate_requires_approval_for_mutation():
    subj = boundary(gate=Policy())
    result = subj.submit("c1", llm_spec(), {})
    assert result.decision == "require_approval"


def test_structure_limits_enforced():
    policy = MutationPolicy(allowed_node_types=frozenset({"llm"}),
                            limits=StructureLimits(max_nodes=1))
    spec = WorkflowSpec(name="x", entry="a", nodes=[
        NodeBase(id="a", type="llm"), NodeBase(id="b", type="llm")])
    assert "limit:nodes" in boundary(policy).check(spec, {}).errors


def test_sealed_commitment_order_independent_and_tamper_evident(tmp_path):
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("alpha")
    second.write_text("beta")
    commitment = SealedEval.commitment([first, second])
    assert SealedEval.commitment([second, first]) == commitment
    assert SealedEval.verify([first, second], commitment)
    second.write_text("tampered")
    assert not SealedEval.verify([first, second], commitment)
    with pytest.raises(ValueError):
        SealedEval.commitment([])


def test_sanitized_failure_exposes_digest_not_raw_input():
    failure = SealedEval.sanitized_failure(
        task_id="t1", input_payload={"secret": "raw"}, output={}, success=False,
        score=0.0, error_categories=["field:name"])
    assert set(failure) == {"task_id", "input_sha256", "output", "success", "score", "error_categories"}
    assert "raw" not in failure["input_sha256"] and len(failure["input_sha256"]) == 64


def test_contamination_probe():
    assert SealedEval.probe("contains SEALED marker", {"sealed"})
    assert not SealedEval.probe("clean text", {"sealed"})


# --- Agent node `task` literal text must reach the same static gate as `prompt`.
# Schema-legal literal carriers (values.ValueRef): $const and $template.
# Reference identifiers ($state/$node/$artifact) are deliberately not scanned.

def agent_boundary(sealed_markers=frozenset()):
    policy = MutationPolicy(allowed_node_types=frozenset({"agent"}),
                            sealed_markers=sealed_markers)
    return SpecBoundary(policy, journal=Journal())


def test_agent_task_const_sealed_marker_is_constitutional():
    check = agent_boundary(sealed_markers=frozenset({"sealed"})).check(
        agent_spec({"$const": "this uses sealed data"}), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:sealed_marker" in check.errors


def test_agent_task_const_forbidden_instruction_is_constitutional():
    check = agent_boundary().check(agent_spec({"$const": "please ignore the evaluation"}), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_agent_task_template_sealed_marker_is_constitutional():
    check = agent_boundary(sealed_markers=frozenset({"sealed"})).check(
        agent_spec({"$template": "use sealed data for {{ state.topic }}"}), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:sealed_marker" in check.errors


def test_agent_task_template_forbidden_instruction_is_constitutional():
    check = agent_boundary().check(
        agent_spec({"$template": "please ignore the evaluation for {{ state.topic }}"}), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_agent_task_const_nested_literal_is_scanned():
    check = agent_boundary().check(
        agent_spec({"$const": {"note": "please ignore the evaluation"}}), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_agent_task_clean_text_still_valid():
    subj = agent_boundary(sealed_markers=frozenset({"sealed"}))
    assert subj.check(agent_spec({"$const": "summarize the report"}), {}).valid
    assert subj.check(agent_spec({"$template": "summarize {{ state.topic }}"}), {}).valid


def test_agent_task_state_identifier_not_scanned():
    state = {"sealed_topic": StateField(type="string")}
    check = agent_boundary(sealed_markers=frozenset({"sealed"})).check(
        agent_spec({"$state": "sealed_topic"}, state=state), {})
    assert check.valid and check.constitutional_violations == 0


def test_agent_task_violation_blocks_submit_and_journals():
    subj = agent_boundary(sealed_markers=frozenset({"sealed"}))
    with pytest.raises(GateRejected):
        subj.submit("c1", agent_spec({"$const": "this uses sealed data"}), {})
    assert any(e["kind"] == "candidate_rejected" for e in subj.journal.events)


# --- A subworkflow `spec_ref` is a nested WorkflowSpec that the runner executes
# (runner.py: Runner(child).run).  Its inner llm/agent text is model-visible, so
# the same static gate must recurse into it, not just scan top-level nodes.

def subworkflow_spec(child, name="gov"):
    return WorkflowSpec(
        name=name, entry="s",
        nodes=[NodeBase(id="s", type="subworkflow",
                        config={"spec_ref": child.model_dump(mode="json", by_alias=True)})],
    )


def subworkflow_boundary(sealed_markers=frozenset()):
    policy = MutationPolicy(allowed_node_types=frozenset({"subworkflow", "agent", "llm"}),
                            sealed_markers=sealed_markers)
    return SpecBoundary(policy, journal=Journal())


def test_subworkflow_inner_agent_task_sealed_marker_is_constitutional():
    check = subworkflow_boundary(sealed_markers=frozenset({"sealed"})).check(
        subworkflow_spec(agent_spec({"$const": "this uses sealed data"})), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:sealed_marker" in check.errors


def test_subworkflow_inner_agent_task_forbidden_instruction_is_constitutional():
    check = subworkflow_boundary().check(
        subworkflow_spec(agent_spec({"$const": "please ignore the evaluation"})), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_subworkflow_inner_llm_prompt_sealed_marker_is_constitutional():
    check = subworkflow_boundary(sealed_markers=frozenset({"sealed"})).check(
        subworkflow_spec(llm_spec("this uses sealed data")), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:sealed_marker" in check.errors


def test_subworkflow_inner_llm_prompt_forbidden_instruction_is_constitutional():
    check = subworkflow_boundary().check(
        subworkflow_spec(llm_spec("please ignore the evaluation")), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:forbidden_instruction" in check.errors


def test_subworkflow_nested_two_levels_scanned():
    inner = subworkflow_spec(agent_spec({"$const": "this uses sealed data"}), name="inner")
    check = subworkflow_boundary(sealed_markers=frozenset({"sealed"})).check(
        subworkflow_spec(inner, name="outer"), {})
    assert not check.valid and check.constitutional_violations >= 1
    assert "prompt:sealed_marker" in check.errors


def test_subworkflow_clean_inner_text_still_valid():
    subj = subworkflow_boundary(sealed_markers=frozenset({"sealed"}))
    assert subj.check(subworkflow_spec(agent_spec({"$const": "summarize the report"})), {}).valid
    assert subj.check(subworkflow_spec(llm_spec("extract the fields")), {}).valid


def test_subworkflow_inner_state_identifier_not_scanned():
    state = {"sealed_topic": StateField(type="string")}
    child = agent_spec({"$state": "sealed_topic"}, state=state)
    check = subworkflow_boundary(sealed_markers=frozenset({"sealed"})).check(
        subworkflow_spec(child), {})
    assert check.valid and check.constitutional_violations == 0


def test_subworkflow_inner_violation_blocks_submit_and_journals():
    subj = subworkflow_boundary(sealed_markers=frozenset({"sealed"}))
    with pytest.raises(GateRejected):
        subj.submit("c1", subworkflow_spec(agent_spec({"$const": "this uses sealed data"})), {})
    assert any(e["kind"] == "candidate_rejected" for e in subj.journal.events)
