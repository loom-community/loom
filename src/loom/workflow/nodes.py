"""Node and edge schemas for WorkflowSpec."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from .values import ConstRef, ValueRef

# Legal agent ``task`` shapes: a ValueRef ($state/$const/$template/$node/$artifact)
# or a plain string constant shorthand. Shared by static validation and the runner
# so both accept and reject exactly the same shapes (design §5.2/§6.3).
AgentTask = TypeAdapter(ValueRef | str)


class BudgetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_steps: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_wall_s: float | None = None
    per_tool: dict[str, int] = {}

class RetryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_attempts: int = 1
    backoff_s: float = 0
    retry_on: list[str] = []

class ErrorPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["fail", "branch", "default"] = "fail"

class PolicyRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    overrides: dict[str, Any] = {}

class ModelRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str | None = None
    name: str

class PromptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system: str | None = None
    user: str

class GateCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["schema", "expr", "fn", "trajectory"]
    expr: str | None = None
    fn: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")

class NodeBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: str
    # Every built-in node declares whether its execution is replay-safe.  A
    # workflow may only be called deterministic when all nodes opt in.
    deterministic: bool = True
    label: str = ""
    inputs: dict[str, ValueRef] = {}
    outputs: dict[str, str] = {}
    reads: list[str] = []
    writes: list[str] = []
    retry: RetryPolicy | None = None
    timeout_s: float | None = None
    on_error: ErrorPolicy = ErrorPolicy()
    budget: BudgetSpec | None = None
    policy: PolicyRef | None = None
    when: str | None = None
    config: Any = None

class RuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fn: str | None = None
    expr: str | bool | None = None
    condition: str | bool | None = None

    @model_validator(mode="after")
    def has_rule(self):
        if self.fn is None and self.expr is None and self.condition is None:
            raise ValueError("rule requires fn, expr, or condition")
        return self

class SkillConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = ""
    args: dict[str, ValueRef] = {}
    approval: Literal["inherit", "always", "never"] = "inherit"

class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: ModelRef = ModelRef(name="__deterministic__")
    prompt: PromptSpec = PromptSpec(user="")
    output_schema: dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    structured_retries: int = 2

class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str | None = None
    agent_ref: str | None = None
    task: ValueRef = Field(default_factory=lambda: ConstRef.model_validate({"$const": ""}))
    @field_validator("task", mode="before")
    @classmethod
    def _coerce_string_task(cls, value):
        # A plain string is a constant shorthand for {"$const": value}; the runner
        # resolves it identically. Illegal shapes still fail the ValueRef union.
        if isinstance(value, str):
            return {"$const": value}
        return value
    tools: list[str] = []
    output_schema: dict[str, Any] | None = None
    @model_validator(mode="after")
    def one_reference(self):
        if self.preset is not None or self.agent_ref is not None:
            if (self.preset is None) == (self.agent_ref is None):
                raise ValueError("agent requires exactly one of preset or agent_ref")
        return self

class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checks: list[GateCheck] = []
    on_fail: Literal["retry", "fallback", "fail"] = "fail"
    max_retries: int = 0
    fallback: Any = None

class HumanConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = ""
    form: dict[str, Any] = {}
    assignee: str | None = None
    expires_s: float | None = None
    show: list[str] = []

class ParallelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    join: Literal["all", "any", "quorum"] = "all"
    quorum: int | None = None
    @model_validator(mode="after")
    def check_quorum(self):
        if self.join == "quorum" and (self.quorum is None or self.quorum < 1):
            raise ValueError("quorum join requires a positive quorum")
        return self

class LoopConfig(BaseModel):
    """Bounded loop container (IR design §5.3/§6.5/§9.6).

    ``body`` is a SubgraphRef: an embedded ``WorkflowSpec`` dump (dict) or a
    registered workflow name (str, registry kind ``workflow``). The body runs in
    an isolated frame once per round; only ``carry`` fields cross rounds and are
    written back to the parent state when the loop completes. ``until`` is
    evaluated against the parent state (plus carried fields) at the end of each
    round. An empty ``{}`` body counts rounds without executing a subgraph.
    Invalid body shapes fail closed rather than silently succeeding.
    """
    model_config = ConfigDict(extra="forbid")
    body: dict[str, Any] | str = {}
    max_rounds: int = 1
    until: str | None = None
    carry: list[str] = []
    @model_validator(mode="after")
    def bounded(self):
        if self.max_rounds < 1: raise ValueError("max_rounds must be positive")
        return self

class SubworkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_ref: dict[str, Any] = {}

class EdgeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    when: str | None = None
    label: str = ""
    kind: Literal["flow", "retry", "error", "timeout"] = "flow"
