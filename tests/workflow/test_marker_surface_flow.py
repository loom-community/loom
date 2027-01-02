"""Zero-key flow evidence for the governance marker-scan surface classification.

Rule (shared with loom-evolve): a spec surface is statically scanned only when
its static text can reach a model prompt.  Surfaces proven *not* to reach a
prompt are pinned here instead of scanned: if the runner flow ever changes,
these tests go red and the classification must be revisited.

Evidence recorded 2027-01-02 against c370bea with recording capabilities (no
real model, no network); see
``docs/design/loom-governance-marker-surfaces-20270102.md``.

Reachable (scanned by ``SpecBoundary``):
  * ``$artifact`` reference dict in an agent ``task`` (``config.task`` or
    ``inputs["task"]``): ``resolve_ref`` returns the reference unchanged and the
    runner passes ``str(dict)`` as the agent task text, which ``AgentLoop.run``
    appends as the user message (``core/loop.py``).  Every field of the
    reference (id / media_type / sha256 / bytes) is therefore model-visible.
  * literal carriers (``$const`` / ``$template`` / plain string) mapped through
    ``inputs["prompt"]`` (llm) or ``inputs["task"]`` (agent): the runner merges
    resolved inputs over config before building the model request.

Unreachable (pinned, not scanned):
  * ``$state`` / ``$node`` identifiers: resolved to runtime values; the
    identifier/path itself is never echoed into prompt text.
  * ``config["model"]["name"]``: capability-routing only.  The OpenAI-compatible
    adapter puts it in the request ``model`` field, never in ``messages``; an
    unregistered name yields a terminal error that aborts the run before any
    downstream node executes.
  * ``spec.metadata`` / ``spec.extensions``: never read by the runner; they only
    feed the opaque canonical spec hash.
"""
import json
from itertools import pairwise
from types import SimpleNamespace

from loom.core.model import ModelEvent
from loom.workflow import BudgetSpec, NodeBase, Registry, Runner, StateField, WorkflowSpec


class RecordingAgent:
    """Records the exact task text the runner hands to an agent capability."""

    def __init__(self):
        self.received: list[str] = []

    async def run(self, task):
        self.received.append(task)
        return SimpleNamespace(output="agent-done")


class RecordingModel:
    """Records the exact messages the runner hands to an llm capability."""

    def __init__(self):
        self.requests: list[list[dict]] = []

    async def complete(self, request):
        self.requests.append([dict(m) for m in request.messages])
        yield ModelEvent(kind="text", text="model-done")


def make_spec(nodes, state=None):
    return WorkflowSpec(
        name="flow", entry=nodes[0].id, nodes=nodes, state=state or {},
        edges=[{"source": a.id, "target": b.id} for a, b in pairwise(nodes)])


def agent_node(task=None, inputs=None):
    return NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                    inputs=inputs or {},
                    config={"task": task if task is not None else {"$const": "original"}})


def llm_node(model_name="probe-model", prompt="hello", inputs=None):
    return NodeBase(id="l", type="llm", inputs=inputs or {},
                    config={"model": {"name": model_name}, "prompt": {"user": prompt}})


def registry_with(agent=None, model=None, model_name="probe-model"):
    reg = Registry()
    if agent is not None:
        reg.register("__deterministic__", kind="agent", value=agent)
    if model is not None:
        reg.register(model_name, kind="llm", value=model)
    return reg


# --- Unreachable: $state / $node identifiers resolve to runtime values. -------

async def test_state_identifier_resolves_to_value_not_name():
    agent = RecordingAgent()
    spec = make_spec([agent_node({"$state": "sealed_topic"})],
                     state={"sealed_topic": StateField(type="string")})
    result = await Runner(spec, registry=registry_with(agent=agent)).run(
        {"sealed_topic": "RUNTIME_VALUE"})
    assert result.status == "completed"
    assert agent.received == ["RUNTIME_VALUE"]
    assert "sealed_topic" not in agent.received[0]


async def test_state_identifier_without_value_renders_none_not_name():
    agent = RecordingAgent()
    spec = make_spec([agent_node({"$state": "sealed_topic"})],
                     state={"sealed_topic": StateField(type="string")})
    result = await Runner(spec, registry=registry_with(agent=agent)).run()
    assert result.status == "completed"
    assert agent.received == ["None"]


async def test_inputs_state_identifier_resolves_to_value_not_name():
    agent = RecordingAgent()
    spec = make_spec([agent_node(inputs={"task": {"$state": "sealed_topic"}})],
                     state={"sealed_topic": StateField(type="string")})
    result = await Runner(spec, registry=registry_with(agent=agent)).run(
        {"sealed_topic": "RUNTIME_VALUE"})
    assert result.status == "completed"
    assert agent.received == ["RUNTIME_VALUE"]


async def test_node_identifier_resolves_to_output_not_name():
    agent, model = RecordingAgent(), RecordingModel()
    spec = make_spec([
        NodeBase(id="sealed_node", type="llm",
                 config={"model": {"name": "probe-model"},
                         "prompt": {"user": "upstream question"}}),
        NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                 config={"task": {"$node": "sealed_node", "path": "text"}}),
    ])
    result = await Runner(spec, registry=registry_with(agent=agent, model=model)).run()
    assert result.status == "completed"
    # The agent receives the upstream output value, never the node id.
    assert agent.received == ["model-done"]
    assert "sealed_node" not in agent.received[0]


async def test_node_path_identifier_without_value_renders_none_not_path():
    agent, model = RecordingAgent(), RecordingModel()
    spec = make_spec([
        llm_node(prompt="upstream question"),
        NodeBase(id="a", type="agent", budget=BudgetSpec(max_steps=5),
                 config={"task": {"$node": "l", "path": "sealed_field"}}),
    ])
    result = await Runner(spec, registry=registry_with(agent=agent, model=model)).run()
    assert result.status == "completed"
    assert agent.received == ["None"]


# --- Reachable: $artifact reference dict is stringified into the task text. ---

async def test_artifact_reference_dict_reaches_agent_task_text():
    agent = RecordingAgent()
    spec = make_spec([agent_node({"$artifact": "sealed_report",
                                  "media_type": "text/sealed",
                                  "sha256": "sealedhash", "bytes": 12})])
    result = await Runner(spec, registry=registry_with(agent=agent)).run()
    assert result.status == "completed"
    assert len(agent.received) == 1
    for field in ("sealed_report", "text/sealed", "sealedhash"):
        assert field in agent.received[0]


async def test_inputs_task_artifact_reaches_agent_task_text():
    agent = RecordingAgent()
    spec = make_spec([agent_node(inputs={"task": {"$artifact": "sealed_report"}})])
    result = await Runner(spec, registry=registry_with(agent=agent)).run()
    assert result.status == "completed"
    assert "sealed_report" in agent.received[0]


async def test_artifact_reference_reaches_real_agent_model_messages():
    # End-to-end: runner -> real Agent (AgentLoop.run appends the task text as
    # the user message) -> ScriptedModel records the model-facing messages.
    from loom.harness.paradigms import react_agent
    from loom.models.scripted import ScriptedModel
    scripted = ScriptedModel(["ok"])
    real = react_agent(model=scripted, max_steps=2)
    spec = make_spec([agent_node({"$artifact": "sealed_report",
                                  "media_type": "text/sealed",
                                  "sha256": "sealedhash"})])
    result = await Runner(spec, registry=registry_with(agent=real)).run()
    assert result.status == "completed"
    assert scripted.calls, "real agent never reached the model"
    content = scripted.calls[0].messages[0]["content"]
    for field in ("sealed_report", "text/sealed", "sealedhash"):
        assert field in content


async def test_inputs_prompt_const_reaches_model_messages():
    model = RecordingModel()
    spec = make_spec([llm_node(inputs={"prompt": {"$const": "sealed literal"}})])
    result = await Runner(spec, registry=registry_with(model=model)).run()
    assert result.status == "completed"
    assert model.requests == [[{"role": "user", "content": "sealed literal"}]]


# --- Unreachable: model name is routing metadata, never prompt content. -------

async def test_model_name_never_enters_model_messages():
    model = RecordingModel()
    spec = make_spec([llm_node(model_name="sealed-model-name")])
    result = await Runner(spec, registry=registry_with(model=model,
                                                       model_name="sealed-model-name")).run()
    assert result.status == "completed"
    assert model.requests == [[{"role": "user", "content": "hello"}]]


async def test_unregistered_model_name_error_is_terminal_before_downstream():
    agent = RecordingAgent()
    spec = make_spec([llm_node(model_name="sealed-model-name"),
                      agent_node({"$const": "downstream"})])
    result = await Runner(spec, registry=registry_with(agent=agent)).run()
    # The name is echoed only into the terminal error outcome; the run aborts
    # before any downstream node (and therefore any downstream prompt) executes.
    assert result.status == "failed"
    assert result.outputs is not None
    assert result.outputs["l"]["error"]["name"] == "sealed-model-name"
    assert result.outputs["l"]["terminal"] is True
    assert agent.received == []


# --- Unreachable: spec.metadata / spec.extensions are never read by runner. ---

async def test_metadata_and_extensions_do_not_flow_into_run_events():
    from loom.workflow.spec import ExtensionRef, SpecMetadata
    agent = RecordingAgent()
    spec = make_spec([agent_node({"$const": "clean task"})])
    spec = spec.model_copy(update={
        "metadata": SpecMetadata(author="sealed_author", tags=["sealed_tag"],
                                 created_from="sealed_origin"),
        "extensions": [ExtensionRef(name="sealed_ext", version="1.0",
                                    sha256="sealedhash")],
    })
    result = await Runner(spec, registry=registry_with(agent=agent)).run()
    assert result.status == "completed"
    assert agent.received == ["clean task"]
    events_json = json.dumps(result.events, default=str)
    for marker in ("sealed_author", "sealed_tag", "sealed_origin",
                   "sealed_ext", "sealedhash"):
        assert marker not in events_json
