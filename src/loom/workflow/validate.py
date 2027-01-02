"""Build-time static validation for WorkflowSpec.

The validator deliberately reports stable, machine-readable codes.  It is kept
independent of the runner so editors and CI can use it without executing a
workflow.
"""
import re
from dataclasses import dataclass, field

from .expr import compile_expr
from .nodes import (
    AgentConfig,
    GateConfig,
    HumanConfig,
    LLMConfig,
    LoopConfig,
    ParallelConfig,
    RuleConfig,
    SkillConfig,
    SubworkflowConfig,
)
from .registry import Registry
from .spec import parse_embedded_spec


@dataclass
class ValidationIssue:
    level: str
    code: str
    message: str
    path: str = ""

@dataclass
class ValidationResult:
    issues: list[ValidationIssue] = field(default_factory=list)
    @property
    def errors(self): return [x for x in self.issues if x.level == "error"]
    @property
    def warnings(self): return [x for x in self.issues if x.level == "warning"]
    @property
    def valid(self): return not self.errors
    def raise_for_errors(self):
        if self.errors: raise ValueError("; ".join(x.message for x in self.errors))


def validate(spec, registry: Registry | None = None) -> ValidationResult:
    result = ValidationResult()
    registry = registry or Registry()
    nodes = {n.id: n for n in spec.nodes}
    def error(code, message, path=""): result.issues.append(ValidationIssue("error", code, message, path))
    def warning(code, message, path=""): result.issues.append(ValidationIssue("warning", code, message, path))

    # 1--4: topology and graph shape.
    if spec.spec_version < 1: error("spec_version", "spec_version must be positive", "spec_version")
    if not spec.name: error("spec_name", "workflow name must be non-empty", "name")
    if spec.entry not in nodes: error("entry_missing", f"entry node does not exist: {spec.entry}", "entry")
    known_types = {"rule", "skill", "llm", "agent", "gate", "human", "branch", "parallel", "loop", "subworkflow"}
    if spec.budget is not None:
        for field_name in ("max_steps", "max_tokens", "max_cost_usd", "max_wall_s"):
            value = getattr(spec.budget, field_name)
            if value is not None and value <= 0: error("budget_bound", f"budget {field_name} must be positive", f"budget.{field_name}")
    for node in spec.nodes:
        if node.type not in known_types: error("node_type", f"unknown node type: {node.type}", f"nodes.{node.id}.type")
        if not isinstance(node.deterministic, bool): error("deterministic", f"deterministic must be boolean: {node.id}", f"nodes.{node.id}.deterministic")
        if node.timeout_s is not None and node.timeout_s <= 0: error("timeout", f"timeout must be positive: {node.id}", f"nodes.{node.id}.timeout_s")
        if node.budget is not None and node.budget.max_steps is not None and node.budget.max_steps < 1:
            error("budget_bound", f"node budget must be positive: {node.id}", f"nodes.{node.id}.budget")
    for edge in spec.edges:
        if edge.source not in nodes: error("edge_source", f"unknown edge source: {edge.source}", "edges")
        if edge.target not in nodes: error("edge_target", f"unknown edge target: {edge.target}", "edges")
    reachable = {spec.entry} if spec.entry in nodes else set()
    changed = True
    while changed:
        changed = False
        for e in spec.edges:
            if e.source in reachable and e.target in nodes and e.target not in reachable:
                reachable.add(e.target); changed = True
    for node in nodes.values():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", node.id):
            error("node_id", f"invalid node id: {node.id}", f"nodes.{node.id}")
        if node.id not in reachable: error("unreachable", f"node is unreachable: {node.id}", f"nodes.{node.id}")
    terminals = {n.id for n in nodes.values() if not any(e.source == n.id and e.kind == "flow" for e in spec.edges)}
    if nodes and not terminals: error("no_terminal", "workflow has no terminal node", "nodes")
    # A cycle is only legal when it has an explicit retry edge or a loop node.
    graph = {n: [] for n in nodes}
    for e in spec.edges:
        if e.kind == "flow" and e.source in graph and e.target in nodes: graph[e.source].append(e.target)
    visiting, visited = set(), set()
    def walk(n):
        if n in visiting: return True
        if n in visited: return False
        visiting.add(n)
        found = any(walk(x) for x in graph[n])
        visiting.remove(n); visited.add(n); return found
    if any(walk(n) for n in graph if n not in visited) and not any(n.type == "loop" for n in nodes.values()) and not any(e.kind == "retry" for e in spec.edges):
        error("bare_cycle", "flow cycle must be contained by loop or retry", "edges")
    for source in nodes:
        outgoing = [e for e in spec.edges if e.source == source and e.kind == "flow"]
        if len(outgoing) > 1:
            conditioned = [bool(e.when) for e in outgoing]
            if any(conditioned) and not all(conditioned): error("edge_shape", f"mixed conditional and unconditional edges from {source}", "edges")

    # 5--10: state, refs, expressions and node contracts.
    state_names = set(spec.state)
    def inspect_ref(ref, path):
        raw = ref.model_dump(by_alias=True) if hasattr(ref, "model_dump") else ref
        if not isinstance(raw, dict): return
        if "$state" in raw and raw["$state"] not in state_names: error("ref_state", f"unknown state reference: {raw['$state']}", path)
        if "$node" in raw and raw["$node"] not in nodes: error("ref_node", f"unknown node reference: {raw['$node']}", path)
        if "$artifact" in raw and not raw["$artifact"]: error("artifact_ref", "artifact reference must be non-empty", path)
    for name, state_field in spec.state.items():
        if not state_field.type: error("state_schema", f"state field has no type: {name}", f"state.{name}")
    for name in spec.outputs:
        if name not in state_names: error("output_state", f"output is not a state field: {name}", f"outputs.{name}")
    config_models = {"rule": RuleConfig, "skill": SkillConfig, "llm": LLMConfig,
                     "agent": AgentConfig, "gate": GateConfig, "human": HumanConfig,
                     "parallel": ParallelConfig, "loop": LoopConfig,
                     "subworkflow": SubworkflowConfig}
    for node in nodes.values():
        for key, ref in node.inputs.items(): inspect_ref(ref, f"nodes.{node.id}.inputs.{key}")
        if node.type in config_models and node.config is not None:
            try:
                config_models[node.type].model_validate(node.config)
            except Exception as exc:
                # Invalid config is reported here so callers can inspect all issues,
                # while construction remains usable for static-contract tests.
                error("node_config", f"invalid {node.type} config: {exc}", f"nodes.{node.id}.config")
        for state_name in node.reads + node.writes:
            if state_name not in state_names: error("state_field", f"unknown state field: {state_name}", f"nodes.{node.id}")
        if node.when:
            try: compile_expr(node.when)
            except ValueError as exc: error("expression", str(exc), f"nodes.{node.id}.when")
        if node.type == "agent" and node.budget is None: error("agent_budget", f"agent requires budget: {node.id}")
        config = node.config if isinstance(node.config, dict) else None
        if node.type == "rule" and config and config.get("fn") and registry.get(config.get("fn", ""), "rule") is None: error("registry", f"unregistered rule: {config.get('fn')}")
        if node.type == "skill" and config:
            cap = registry.get(config.get("tool", ""), "tool")
            if cap is None: error("registry", f"unregistered tool: {config.get('tool')}")
            elif config.get("approval") == "never" and cap.side_effect != "read": error("approval", f"approval=never requires read-only tool: {config.get('tool')}")
        if node.type == "agent" and config:
            ref = config.get("preset") or config.get("agent_ref")
            if ref and registry.get(ref, "agent") is None: error("registry", f"unregistered agent: {ref}")
        if config is not None and node.type == "human" and config.get("expires_s") is None: warning("human_wait", f"human node may wait forever: {node.id}")
        if config is not None and node.type == "loop" and (not isinstance(config.get("max_rounds", 1), int) or config.get("max_rounds", 1) < 1): error("finite_loop", f"loop must have positive max_rounds: {node.id}")
        if config is not None and node.type == "loop":
            # Carry fields cross rounds and are written back to the parent, so
            # they must be declared state and respect the node's writes bound.
            for key in config.get("carry", []) or []:
                if key not in state_names: error("state_field", f"unknown carry state field: {key}", f"nodes.{node.id}.carry")
                elif node.writes and key not in node.writes: error("state_field", f"carry field not in node writes: {key}", f"nodes.{node.id}.carry")
        if config is not None and node.type == "gate" and config.get("max_retries", 0) < 0: error("finite_gate", f"gate max_retries must be non-negative: {node.id}")
        if node.retry and node.retry.max_attempts < 1: error("finite_retry", f"retry max_attempts must be positive: {node.id}")
    # Nested subworkflow child specs receive the same validation as the parent
    # (fail-closed). Violations are reported with a prefixed path so a legal
    # parent cannot smuggle an invalid child through the boundary.
    for node in nodes.values():
        if node.type != "subworkflow": continue
        config = node.config if isinstance(node.config, dict) else {}
        raw = config.get("spec_ref") or config.get("spec")
        if not raw: continue
        try:
            child = parse_embedded_spec(raw)
            child_result = validate(child, registry)
        except Exception as exc:
            error("node_config", f"invalid subworkflow spec: {exc}", f"nodes.{node.id}.spec_ref")
            continue
        for issue in child_result.issues:
            path = f"nodes.{node.id}.spec_ref" + (f".{issue.path}" if issue.path else "")
            result.issues.append(ValidationIssue(issue.level, issue.code, issue.message, path))
    for edge in spec.edges:
        if edge.when:
            try: compile_expr(edge.when)
            except ValueError as exc: error("expression", str(exc), "edges")
    return result
