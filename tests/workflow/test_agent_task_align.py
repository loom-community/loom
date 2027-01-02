"""Agent ``task`` shape is consistent between static validate and the runner.

Design §5.2/§6.3 types ``task: ValueRef``; a plain string is a constant shorthand
coerced to ``{"$const": ...}`` (the same scalar-constant convenience the shared
resolver gives node inputs). Legal tasks (ValueRef dicts and plain strings) pass
both sides; illegal shapes (numbers, lists, dicts that are not a ValueRef) are
rejected by both. The fixed $const/$template/$state paths keep working.
"""
from types import SimpleNamespace

import pytest

from loom.workflow import BudgetSpec, NodeBase, Runner, WorkflowSpec
from loom.workflow.governance import MutationPolicy, SpecBoundary
from loom.workflow.journal import Journal
from loom.workflow.registry import Registry


class RecordingAgent:
    def __init__(self):
        self.tasks = []

    async def run(self, task):
        self.tasks.append(task)
        return SimpleNamespace(output="ok")


def registry():
    reg = Registry()
    agent = RecordingAgent()
    reg.register("worker", kind="agent", value=agent)
    return reg, agent


def task_spec(task):
    return WorkflowSpec(
        name="t", entry="a", budget=BudgetSpec(max_steps=5),
        nodes=[NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                        config={"preset": "worker", "task": task})],
    )


def boundary(reg):
    return SpecBoundary(MutationPolicy(), journal=Journal(), registry=reg)


@pytest.mark.parametrize("task,expected", [
    ("go", "go"),
    ({"$const": "go"}, "go"),
])
@pytest.mark.asyncio
async def test_legal_task_passes_validate_and_runner(task, expected):
    reg, agent = registry()
    spec = task_spec(task)
    assert spec.validate(reg).valid
    assert boundary(reg).check(spec, {}).valid
    result = await Runner(spec, registry=reg).run()
    assert result.status == "completed"
    assert agent.tasks == [expected]


@pytest.mark.asyncio
async def test_template_and_state_task_paths_still_work():
    reg, agent = registry()
    spec = WorkflowSpec(
        name="t", entry="a", budget=BudgetSpec(max_steps=5),
        state={"topic": {"type": "string"}},
        nodes=[NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                        config={"preset": "worker", "task": {"$template": "do {{state.topic}}"}})],
    )
    assert spec.validate(reg).valid
    result = await Runner(spec, registry=reg).run({"topic": "world"})
    assert result.status == "completed"
    assert agent.tasks == ["do world"]


@pytest.mark.parametrize("task", [123, ["a"], {"bogus": 1}, {"$state": 123}])
@pytest.mark.asyncio
async def test_illegal_task_rejected_by_both(task):
    reg, agent = registry()
    spec = task_spec(task)
    assert not spec.validate(reg).valid
    assert not boundary(reg).check(spec, {}).valid
    result = await Runner(spec, registry=reg).run()
    assert result.status == "failed"
    assert result.stop_reason["code"] == "invalid_agent_task"
    assert agent.tasks == []


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.asyncio
async def test_plain_string_task_consistent_in_nested_subworkflow(depth):
    reg, agent = registry()
    inner = task_spec("go")
    parent = inner
    for _ in range(depth):
        parent = WorkflowSpec(
            name="wrap", entry="s", budget=BudgetSpec(max_steps=20),
            nodes=[NodeBase(id="s", type="subworkflow", budget=BudgetSpec(max_steps=20),
                            config={"spec_ref": parent.model_dump(mode="json", by_alias=True)})],
        )
    assert parent.validate(reg).valid
    result = await Runner(parent, registry=reg).run()
    assert result.status == "completed"
    assert agent.tasks == ["go"]


@pytest.mark.asyncio
async def test_default_empty_task_passes_both():
    reg, agent = registry()
    spec = WorkflowSpec(
        name="t", entry="a", budget=BudgetSpec(max_steps=5),
        nodes=[NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                        config={"preset": "worker"})],
    )
    assert spec.validate(reg).valid
    result = await Runner(spec, registry=reg).run()
    assert result.status == "completed"
    assert agent.tasks == [""]
