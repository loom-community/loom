"""WorkflowSpec top-level model."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .nodes import BudgetSpec, EdgeSpec, NodeBase, PolicyRef


class SpecMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    author: str | None = None
    tags: list[str] = []
    origin: Literal["builder", "studio", "import", "preset"] = "builder"
    created_from: str | None = None

class FieldSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    default: Any = None
    description: str = ""

class StateField(FieldSpec):
    reducer: str = "replace"
    sensitive: bool = False

class ExtensionRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    version: str
    sha256: str

class WorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_version: int = 1
    name: str
    description: str = ""
    metadata: SpecMetadata = SpecMetadata()
    inputs: dict[str, FieldSpec] = {}
    outputs: dict[str, FieldSpec] = {}
    state: dict[str, StateField] = {}
    nodes: list[NodeBase]
    edges: list[EdgeSpec] = []
    entry: str
    budget: BudgetSpec | None = None
    policy: PolicyRef | None = None
    extensions: list[ExtensionRef] = []

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str) -> str:
        import re
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", value):
            raise ValueError("name must match [a-z][a-z0-9_-]{0,63}")
        return value

    @field_validator("nodes")
    @classmethod
    def unique_nodes(cls, value: list[NodeBase]) -> list[NodeBase]:
        ids = [node.id for node in value]
        if len(ids) != len(set(ids)): raise ValueError("node ids must be unique")
        return value

    @property
    def deterministic(self) -> bool:
        return all(node.deterministic for node in self.nodes)

    def node(self, node_id: str) -> NodeBase:
        for node in self.nodes:
            if node.id == node_id: return node
        raise KeyError(node_id)

    def validate(self, registry=None):
        from .validate import validate
        return validate(self, registry)

    def to_source(self) -> str:
        """Return readable, executable Python which reconstructs this spec."""
        import pprint
        payload = pprint.pformat(self.model_dump(mode="json", by_alias=True), sort_dicts=False, width=100)
        return (
            "from loom.workflow import WorkflowSpec\n\n"
            f"spec = WorkflowSpec.model_validate({payload})\n"
        )

    # Explicit aliases make the export available from both the IR and builder APIs.
    export_python = to_source
    to_python = to_source


def parse_embedded_spec(data: Any) -> WorkflowSpec:
    """Parse an embedded child spec (subworkflow ``spec_ref`` / loop ``body``).

    Accepts a ``WorkflowSpec`` instance or a raw dump (ordinary pydantic dumps as
    well as canonical alias dumps; the ``schema_`` field name is normalized to the
    ``schema`` alias). Raises on invalid shapes so callers can fail closed.
    """
    if isinstance(data, WorkflowSpec):
        return data
    if not isinstance(data, dict):
        raise ValueError(f"embedded spec must be a dict or WorkflowSpec, got {type(data).__name__}")
    child = dict(data)
    child["state"] = {name: ({key: value for key, value in field.items() if key != "schema_"}
                             if isinstance(field, dict) else field)
                      for name, field in child.get("state", {}).items()}
    return WorkflowSpec.model_validate(child)
