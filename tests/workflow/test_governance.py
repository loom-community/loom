"""Contract tests for the runtime-enforced self-modification boundary."""
import pytest

from loom.core.policy import Policy
from loom.workflow import (
    BudgetExceeded,
    BudgetLedger,
    GateRejected,
    Journal,
    MutationPolicy,
    NodeBase,
    SealedEval,
    SpecBoundary,
    StructureLimits,
    WorkflowSpec,
    candidate_id,
)


def llm_spec(prompt="extract the fields", name="gov"):
    return WorkflowSpec(
        name=name, entry="answer",
        nodes=[NodeBase(id="answer", type="llm", config={"prompt": {"user": prompt}})],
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
