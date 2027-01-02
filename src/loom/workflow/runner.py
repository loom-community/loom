"""Deterministic, checkpoint-aware workflow executor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .budget import BudgetExceeded, BudgetLedger


def _capability_name(config: dict, node_type: str) -> str:
    if node_type == "skill":
        return config.get("tool", "")
    if node_type == "agent":
        return config.get("agent_ref") or config.get("preset") or "__deterministic__"
    model = config.get("model", {})
    return model.get("name", "") if isinstance(model, dict) else str(model)

import asyncio

from .canonical import spec_hash
from .checkpoint import CheckpointCorruptError, MemoryCheckpointStore, checkpoint_store
from .expr import compile_expr
from .journal import Journal
from .registry import Registry
from .state import StateStore, build_state
from .values import resolve_ref


@dataclass
class WorkflowResult:
    status: str
    state: dict
    journal_ref: str
    events: list[dict]
    stop_reason: str | None = None
    canonical_hash: str | None = None
    outputs: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None

class Runner:
    def __init__(self, spec, checkpoint_store=None, executor=None, registry=None):
        self.spec, self.store, self.executor = spec, checkpoint_store, executor
        self.registry = registry or Registry()
        # Deterministic test/runtime adapters are explicitly registered; they are
        # not presented as real LLM or external tool implementations.
        if registry is None:
            for name, kind in (("scripted", "llm"), ("research", "agent"), ("__deterministic__", "agent"), ("search", "tool"), ("fetch", "tool"), ("publish", "tool")):
                self.registry.register(name, kind=kind, value=lambda state, inputs, node: {})

    async def run(self, inputs=None, run_id="run", *, executor=None, model=None, budget_override=None,
                  stop_after: int | None = None, stop_nodes: set[str] | None = None,
                  skip_breakpoint_once: str | None = None):
        """Run or resume a workflow.

        ``budget_override`` is a tree-wide re-authorization ceiling: on resume
        it replaces this workflow's limits and is propagated to subworkflow
        child envelopes (capped by the parent's remaining headroom), so a
        child that stopped on budget can finish without re-running completed
        child nodes or double-counting settled usage.
        """
        cp = checkpoint_store(self.store)
        try:
            snap = cp.load(run_id) or {}
        except CheckpointCorruptError as exc:
            return self._result("failed", build_state(self.spec, inputs or {}), run_id, Journal(), str(exc), {})
        if snap.get("canonical_hash") and snap["canonical_hash"] != spec_hash(self.spec):
            return self._result("failed", build_state(self.spec, inputs or {}), run_id, Journal(list(snap.get("events", []))), "spec changed; checkpoint rejected", dict(snap.get("outcomes", {})))
        state = build_state(self.spec, {**(inputs or {}), **snap.get("state", {})})
        done = set(snap.get("done", []))
        outcomes = dict(snap.get("outcomes", {}))
        retry_counts = dict(snap.get("retry_counts", {}))
        forced_ready = set(snap.get("forced_ready", []))
        # Child budget allocations survive checkpoints so resume settles only
        # the delta since the last settlement and never re-reserves an
        # envelope that is already outstanding.
        child_allocations = {node_id: {key: dict(value) for key, value in alloc.items()}
                             for node_id, alloc in snap.get("child_allocations", {}).items()}
        self._child_allocations = child_allocations
        self._budget_override = budget_override
        self._step_reserved = False

        def save(budget_snapshot):
            cp.save(run_id, {"state": state.snapshot(), "done": sorted(done), "outcomes": outcomes,
                             "events": journal.events, "budget": budget_snapshot,
                             "retry_counts": retry_counts, "forced_ready": sorted(forced_ready),
                             "child_allocations": child_allocations,
                             "canonical_hash": spec_hash(self.spec)})
        # A retry checkpoint is taken before the forced target executes. Make
        # the recovery invariant explicit even for stores with stale snapshots.
        for forced_id in forced_ready:
            done.discard(forced_id)
            outcomes.pop(forced_id, None)
        journal = Journal(list(snap.get("events", [])))
        # Pending writes are replayed exactly once when a checkpoint was
        # captured between intent and outcome; never invoke the writer again.
        pending_review = False
        recovered_pending = False
        for event in journal.events:
            activation_id = event.get("activation_id")
            if event.get("kind") == "pending_writes" and "output" in event and activation_id not in outcomes:
                writes = event.get("writes", {})
                state.apply(writes)
                output = event.get("output", {})
                journal.outcome(activation_id, output)
                outcomes[activation_id] = output
                done.add(activation_id)
                recovered_pending = True
            elif event.get("kind") == "pending_writes" and activation_id not in outcomes:
                # The writer may have completed but its result was lost. Never
                # invoke a potentially non-idempotent writer a second time.
                state.apply(event.get("writes", {}))
                output = {"recovered": True, "needs_review": True}
                journal.outcome(activation_id, output)
                outcomes[activation_id] = output
                done.add(activation_id)
                pending_review = True
                recovered_pending = True
        if recovered_pending:
            for forced_id in forced_ready:
                done.discard(forced_id)
                outcomes.pop(forced_id, None)
            save(snap.get("budget"))
            if pending_review:
                return self._result("paused", state, run_id, journal, "pending write requires review", outcomes)
        ledger = BudgetLedger.restore(snap["budget"]) if snap.get("budget") else BudgetLedger(budget_override or self.spec.budget)
        if budget_override is not None and snap.get("budget"):
            replacement = BudgetLedger(budget_override)
            for resource, used in ledger.used.items():
                replacement.used[resource] = used
            for resource, reserved in ledger.reserved.items():
                replacement.reserved[resource] = reserved
            ledger = replacement
        self._active_ledger = ledger
        self._active_journal = journal
        self._active_run_id = run_id
        nodes = {n.id: n for n in self.spec.nodes}
        incoming = {n.id: [] for n in self.spec.nodes}
        for edge in self.spec.edges:
            if edge.kind != "retry": incoming.setdefault(edge.target, []).append(edge)
        fn = executor or self.executor
        if model is not None:
            self.registry.capabilities["scripted"] = self.registry.capabilities["scripted"].__class__(
                "scripted", "llm", model
            )
        activations_this_run = 0
        try:
            while len(done) < len(nodes):
                ready = [n for n in self.spec.nodes if n.id not in done and (n.id in forced_ready or self._ready(n, incoming[n.id], done, outcomes, state, inputs or {}))]
                if not ready:
                    return self._result("failed", state, run_id, journal, "no ready nodes", outcomes)
                def ready_key(item):
                    config = item.config if isinstance(item.config, dict) else {}
                    urgent_join = item.type == "parallel" and config.get("join") in {"any", "quorum"}
                    return (0 if item.id in forced_ready else (1 if urgent_join else 2), item.id)
                node = min(ready, key=ready_key)
                # Breakpoint check: pause BEFORE executing a stop_nodes target.
                # skip_breakpoint_once suppresses the check for one specific node
                # so that /step can advance past a breakpoint without looping.
                if stop_nodes and node.id in stop_nodes and node.id != skip_breakpoint_once:
                    journal.append("breakpoint_hit", node_id=node.id)
                    save(ledger.snapshot())
                    return self._result("breakpoint", state, run_id, journal, f"breakpoint:{node.id}", outcomes)
                forced_ready.discard(node.id)
                if node.when and not self._condition(node.when, state, inputs or {}, node):
                    journal.append("node_skipped", node_id=node.id); outcomes[node.id] = {"skipped": True}
                else:
                    ledger.reserve({"steps": 1}, node.id)
                    self._step_reserved = True
                    journal.append("budget_reserved", node_id=node.id, amount={"steps": 1})
                    # Resolve mapped inputs before execution so they can be
                    # recorded in the journal for front-end cursor replay.
                    mapped_inputs = {key: resolve_ref(ref, state=state.snapshot(), inputs=inputs or {}, outputs=outcomes or {}) for key, ref in node.inputs.items()}
                    try:
                        operation = self._execute(node, state, inputs or {}, fn, outcomes)
                        value = await asyncio.wait_for(operation, timeout=node.timeout_s) if node.timeout_s else await operation
                    except TimeoutError:
                        ledger.release({"steps": 1}, node.id); self._step_reserved = False
                        journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="timeout")
                        journal.append("node_timeout", node_id=node.id)
                        value = {"error": {"code": "timeout", "node_id": node.id}, "terminal": True}
                    except asyncio.CancelledError:
                        ledger.release({"steps": 1}, node.id); self._step_reserved = False
                        journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="cancelled")
                        journal.append("node_cancelled", node_id=node.id)
                        return self._result("cancelled", state, run_id, journal, "cancelled", outcomes)
                    except Exception:
                        ledger.release({"steps": 1}, node.id); self._step_reserved = False
                        journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="exception")
                        raise
                    if value.get("human_pending") and not (inputs or {}).get("human_response"):
                        # A pause is not usage: release the in-flight step so
                        # resume does not double-reserve it across checkpoints.
                        ledger.release({"steps": 1}, node.id); self._step_reserved = False
                        journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="human_pending")
                        journal.append("human_pending", activation_id=node.id, prompt=value.get("prompt", ""))
                        save(ledger.snapshot())
                        return self._result("paused", state, run_id, journal, "human input required", outcomes)
                    if isinstance(value, dict) and value.get("retry_requested"):
                        attempt = retry_counts.get(node.id, 0)
                        max_retries = int(value.get("max_retries", 0))
                        ledger.release({"steps": 1}, node.id); self._step_reserved = False
                        journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="retry")
                        if attempt < max_retries:
                            retry_counts[node.id] = attempt + 1
                            retry_targets = [e.target for e in self.spec.edges if e.source == node.id and e.kind == "retry"]
                            stale = set(retry_targets)
                            changed = True
                            while changed:
                                changed = False
                                for edge in self.spec.edges:
                                    if edge.kind != "retry" and edge.source in stale and edge.target not in stale:
                                        stale.add(edge.target)
                                        changed = True
                            for target in stale:
                                done.discard(target)
                                outcomes.pop(target, None)
                                if target in retry_targets:
                                    forced_ready.add(target)
                            journal.append("node_retry", node_id=node.id, attempt=attempt + 1)
                            save(ledger.snapshot())
                            continue
                        value = value.get("fallback", {"error": {"code": "gate_failed"}, "terminal": True})
                    if isinstance(value, dict) and value.get("child_status") not in (None, "completed"):
                        child_status = value["child_status"]
                        if self._step_reserved:
                            ledger.release({"steps": 1}, node.id); self._step_reserved = False
                            journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="child_" + str(child_status))
                        journal.outcome(node.id, value)
                        outcomes[node.id] = value
                        if child_status == "stopped":
                            journal.append("budget_exceeded", node_id=node.id, resource=value.get("error", "child budget"))
                        save(ledger.snapshot())
                        return self._result(child_status, state, run_id, journal, value.get("error", "child workflow failed"), outcomes)
                    if isinstance(value, dict) and value.get("terminal"):
                        journal.outcome(node.id, value, inputs=mapped_inputs)
                        outcomes[node.id] = value
                        save(ledger.snapshot())
                        return self._result("failed", state, run_id, journal, value.get("error", "node failed"), outcomes)
                    if node.type == "parallel":
                        config = node.config if isinstance(node.config, dict) else {}
                        mode = config.get("join")
                        if mode in {"any", "quorum"}:
                            threshold = 1 if mode == "any" else int(config.get("quorum", 1))
                            sources = [e.source for e in self.spec.edges if e.target == node.id and e.kind != "retry"]
                            completed = [source for source in sources if source in done]
                            if len(completed) >= threshold:
                                for source in sources:
                                    if source not in done:
                                        done.add(source)
                                        outcomes[source] = {"cancelled": True}
                                        journal.append("node_cancelled", node_id=source, reason="parallel_join")
                    writes, output = self._normalise(value)
                    if value.get("human_pending"):
                        writes = (inputs or {}).get("human_response", {})
                        output = {"accepted": True}
                    if writes:
                        # Persist the write intent against the pre-write state.
                        # A crash after this save can recover the intent without
                        # invoking the writer again.
                        journal.pending(node.id, writes, output)
                        save(ledger.snapshot())
                        state.apply(writes, allowed=set(node.writes) if node.writes else None)
                    journal.outcome(node.id, output, inputs=mapped_inputs)
                    outcomes[node.id] = output
                    usage = value.get("usage", {}) if isinstance(value, dict) else {}
                    actual = {"steps": usage.get("steps", 1), **{k: v for k, v in usage.items() if k != "steps"}}
                    ledger.settle(actual, node.id); self._step_reserved = False
                    journal.append("budget_settled", node_id=node.id, amount=actual)
                    activations_this_run += 1
                done.add(node.id)
                save(ledger.snapshot())
                # Step limit check: pause AFTER executing stop_after activations.
                if stop_after is not None and activations_this_run >= stop_after and len(done) < len(nodes):
                    return self._result("stepped", state, run_id, journal, f"step_limit:{activations_this_run}", outcomes)
        except BudgetExceeded as exc:
            # Release only the in-flight node step and persist progress so
            # resume (with budget_override) neither leaks budget nor reruns
            # done nodes. A child envelope still outstanding stays reserved:
            # it is the child's authorization for the resumed run.
            if self._step_reserved:
                ledger.release({"steps": 1}, node.id); self._step_reserved = False
                journal.append("budget_released", node_id=node.id, amount={"steps": 1}, reason="budget_exceeded")
            journal.append("budget_exceeded", resource=exc.resource if hasattr(exc, "resource") else str(exc))
            save(ledger.snapshot())
            return self._result("stopped", state, run_id, journal, str(exc), outcomes)
        return self._result("completed", state, run_id, journal, None, outcomes)

    def _ready(self, node, edges, done, outcomes, state, inputs):
        if not edges: return True
        active = [e for e in edges if e.source in done and (not e.when or self._condition(e.when, state, inputs, node))]
        # A parallel join uses its declared policy rather than ordinary OR edges.
        if node.type == "parallel" and node.config and (node.config.get("_join") or node.config.get("join")):
            mode = node.config.get("join", "all")
            if mode == "all": return len(active) == len(edges)
            if mode == "any": return bool(active)
            return len(active) >= int(node.config.get("quorum", 1))
        return bool(active)

    async def _execute(self, node, state, inputs, executor, outcomes=None):
        config = node.config if isinstance(node.config, dict) else {}
        mapped = {key: resolve_ref(ref, state=state.snapshot(), inputs=inputs, outputs=outcomes or {}) for key, ref in node.inputs.items()}
        if mapped:
            config = {**config, **mapped}
        if executor:
            value = executor(node, state.snapshot(), inputs)
            if hasattr(value, "__await__"): value = await value
            return value
        if node.type in {"llm", "agent", "skill"}:
            if config.get("result") is not None:
                return config["result"]
            kind = {"llm": "llm", "agent": "agent", "skill": "tool"}[node.type]
            name = _capability_name(config, node.type)
            cap = self.registry.get(name, kind)
            if cap is None:
                return {"error": {"code": "unregistered_capability", "kind": kind, "name": name}, "terminal": True}
            try:
                value = cap.value
                if node.type == "llm" and hasattr(value, "complete"):
                    from loom.core import ModelRequest
                    prompt = config.get("prompt", "")
                    if isinstance(prompt, dict):
                        prompt = prompt.get("user", "")
                    events = [event async for event in value.complete(ModelRequest([{"role": "user", "content": str(prompt)}]))]
                    if any(event.kind == "exhausted" for event in events):
                        return {"error": {"code": "model_exhausted"}, "terminal": True}
                    return {"text": "".join(event.text for event in events if event.kind == "text")}
                if node.type == "agent" and hasattr(value, "run"):
                    # task is a ValueRef; resolve every legal shape ($const /
                    # $template / $state / $node / $artifact) with the shared
                    # resolver, exactly like node.inputs. The old path only
                    # special-cased $state and handed any other dict to
                    # state.get(...) as a key -> TypeError: unhashable type.
                    raw_task = config.get("task", "")
                    # Enforce the same task shape static validation accepts
                    # (ValueRef or a plain-string constant); reject illegal shapes
                    # fail-closed instead of silently stringifying them.
                    from .nodes import AgentTask
                    try:
                        AgentTask.validate_python(raw_task)
                    except Exception:
                        return {"error": {"code": "invalid_agent_task",
                                          "message": "task must be a ValueRef ($state/$const/$template/$node/$artifact) or a string"},
                                "terminal": True}
                    task = resolve_ref(raw_task, state=state.snapshot(),
                                       inputs=inputs, outputs=outcomes or {})
                    result = await value.run(str(task))
                    return {"text": result.output} if hasattr(result, "output") else result
                if node.type == "skill" and hasattr(value, "call"):
                    args = config.get("args", {})
                    result = value.call(**(args if isinstance(args, dict) else {}))
                    return await result if hasattr(result, "__await__") else result
                if callable(value):
                    value = value(state.snapshot(), inputs, node)
                if hasattr(value, "__await__"): value = await value
                return value
            except Exception as exc:
                return {"error": {"type": type(exc).__name__, "message": str(exc)}, "terminal": True}
        if node.type == "human":
            return {"human_pending": True, "prompt": config.get("prompt", ""), "form": config.get("form", {})}
        if node.type in {"rule", "branch"}:
            expr = config.get("expr", config.get("condition", "False"))
            return {"value": self._condition(expr, state, inputs, node)}
        if node.type == "gate":
            checks = config.get("checks", [])
            passed = all(self._condition(c.get("expr", c) if isinstance(c, dict) else c, state, inputs, node) for c in checks)
            if not passed and config.get("on_fail") == "fallback":
                fallback = config.get("fallback")
                return {"passed": False, "blocked": True, "fallback": fallback, "used_fallback": True}
            if not passed and config.get("on_fail") == "retry":
                return {"passed": False, "blocked": True, "retry_requested": True,
                        "max_retries": int(config.get("max_retries", 0)),
                        "fallback": config.get("fallback", {"error": {"code": "gate_failed"}, "terminal": True})}
            return {"passed": passed, "blocked": not passed, "used_fallback": False}
        if node.type == "loop":
            limit = int(config.get("max_rounds", config.get("max_iterations", 1)))
            body = config.get("body")
            carry = list(config.get("carry", []) or [])
            if callable(body):
                # Runtime-only convenience: a callable cannot be canonicalized
                # into a spec hash, so declarative bodies are the portable form.
                rounds = 0
                while rounds < limit:
                    rounds += 1
                    value = body(state.snapshot(), rounds)
                    if hasattr(value, "__await__"): value = await value
                    if isinstance(value, dict): state.apply(value)
                    if config.get("until") and self._condition(config["until"], state, inputs, node): break
                return {"rounds": rounds}
            # Declarative body (IR design §5.3 SubgraphRef): an embedded
            # WorkflowSpec or a registered workflow name. The subgraph runs in
            # an isolated frame each round; only declared carry fields cross
            # rounds and are written back to the parent at loop completion.
            from .spec import WorkflowSpec
            child_spec = None
            if isinstance(body, str) and body:
                cap = self.registry.get(body, "workflow")
                if cap is None:
                    return {"error": {"code": "unregistered_capability", "kind": "workflow", "name": body}, "terminal": True}
                body = cap.value
            if isinstance(body, WorkflowSpec):
                child_spec = body
            elif isinstance(body, dict) and body:
                child = dict(body)
                child["state"] = {name: ({key: value for key, value in field.items() if key != "schema_"}
                                         if isinstance(field, dict) else field)
                                  for name, field in child.get("state", {}).items()}
                try:
                    child_spec = WorkflowSpec.model_validate(child)
                except Exception as exc:
                    return {"error": {"code": "invalid_loop_body", "message": str(exc)}, "terminal": True}
            elif body not in (None, {}):
                return {"error": {"code": "invalid_loop_body",
                                  "message": f"unsupported loop body shape: {type(body).__name__}"}, "terminal": True}
            if child_spec is not None:
                report = child_spec.validate(self.registry)
                if not report.valid:
                    return {"error": {"code": "invalid_loop_body",
                                      "message": "; ".join(f"{i.code}: {i.message}" for i in report.errors)}, "terminal": True}
            reducers = {name: field.reducer for name, field in self.spec.state.items()}
            rounds = 0
            carried: dict[str, Any] = {}
            while rounds < limit:
                rounds += 1
                if child_spec is not None:
                    view = StateStore({**state.snapshot(), **carried}, reducers)
                    child_budget = node.budget or child_spec.budget
                    ledger = self._active_ledger
                    envelope = {}
                    if child_budget is not None:
                        for resource, field_name in (("steps", "max_steps"), ("tokens", "max_tokens"),
                                                     ("cost", "max_cost_usd"), ("wall_s", "max_wall_s")):
                            value = getattr(child_budget, field_name, None)
                            if value is not None: envelope[resource] = value
                    if envelope:
                        ledger.reserve(envelope, node.id)
                        self._active_journal.append("budget_reserved", node_id=node.id, amount=envelope, scope="child")
                    child_run_id = f"loop:{self._active_run_id}:{node.id}:r{rounds}"
                    result = await Runner(child_spec, self.store, executor, self.registry).run(
                        view.snapshot(), run_id=child_run_id, budget_override=child_budget)
                    actual = dict((result.budget or {}).get("used", {}))
                    if actual:
                        ledger.settle(actual, node.id)
                        self._active_journal.append("budget_settled", node_id=node.id, amount=actual, scope="child")
                    if envelope:
                        unused = {r: v - actual.get(r, 0) for r, v in envelope.items() if v - actual.get(r, 0) > 0}
                        if unused:
                            ledger.release(unused, node.id)
                            self._active_journal.append("budget_released", node_id=node.id, amount=unused, scope="child")
                    if result.status != "completed":
                        return {"status": result.status, "child_status": result.status, "state": result.state,
                                "budget": result.budget, "error": result.stop_reason, "rounds": rounds}
                    for key in carry:
                        if key in result.state: carried[key] = result.state[key]
                if config.get("until"):
                    view = StateStore({**state.snapshot(), **carried}, reducers)
                    if self._condition(config["until"], view, inputs, node): break
            return {"rounds": rounds, "writes": carried}
        if node.type == "subworkflow":
            child = config.get("spec_ref") or config.get("spec")
            if isinstance(child, dict):
                from .spec import WorkflowSpec
                # Accept ordinary pydantic dumps as well as canonical alias dumps.
                child = dict(child)
                child["state"] = {name: ({key: value for key, value in field.items() if key != "schema_"}
                                             if isinstance(field, dict) else field)
                                  for name, field in child.get("state", {}).items()}
                child = WorkflowSpec.model_validate(child)
            if child is not None:
                child_budget = node.budget or child.budget
                override = getattr(self, "_budget_override", None)
                resources = (("steps", "max_steps"), ("tokens", "max_tokens"),
                             ("cost", "max_cost_usd"), ("wall_s", "max_wall_s"))
                # Target child authorization per resource: a tree-wide
                # budget_override re-authorizes the child envelope; otherwise
                # the declared node/child budget stands.
                target = {}
                for resource, field_name in resources:
                    value = getattr(override, field_name, None) if override is not None else None
                    if value is None and child_budget is not None:
                        value = getattr(child_budget, field_name, None)
                    if value is not None:
                        target[resource] = value
                allocations = getattr(self, "_child_allocations", None)
                if allocations is None:
                    allocations = self._child_allocations = {}
                alloc = allocations.setdefault(node.id, {"envelope": {}, "settled": {}, "released": {}})
                ledger = self._active_ledger
                additional = {}
                for resource, total in target.items():
                    add = max(0, total - alloc["envelope"].get(resource, 0))
                    limit = ledger.limits.get(resource)
                    if limit is not None and not isinstance(limit, dict):
                        headroom = limit - ledger.used.get(resource, 0) - ledger.reserved.get(resource, 0)
                        add = min(add, max(0, headroom))
                    if add:
                        additional[resource] = add
                if additional:
                    ledger.reserve(additional, node.id)
                    for resource, add in additional.items():
                        alloc["envelope"][resource] = alloc["envelope"].get(resource, 0) + add
                    self._active_journal.append("budget_reserved", node_id=node.id, amount=additional, scope="child")
                child_run_id = f"sub:{self._active_run_id}:{node.id}"
                if target:
                    from .spec import BudgetSpec
                    child_limit = BudgetSpec(
                        max_steps=alloc["envelope"].get("steps"),
                        max_tokens=alloc["envelope"].get("tokens"),
                        max_cost_usd=alloc["envelope"].get("cost"),
                        max_wall_s=alloc["envelope"].get("wall_s"),
                        per_tool=getattr(child_budget, "per_tool", {}) if child_budget is not None else {})
                else:
                    child_limit = child_budget
                result = await Runner(child, self.store, executor, self.registry).run(state.snapshot(), run_id=child_run_id, budget_override=child_limit)
                # Settle only the delta since the last settlement; cumulative
                # child usage is read from the child ledger, never re-summed
                # from its journal on every resume.
                actual = dict((result.budget or {}).get("used", {}))
                delta = {}
                for resource, cumulative in actual.items():
                    change = cumulative - alloc["settled"].get(resource, 0)
                    if change:
                        delta[resource] = change
                for resource, change in delta.items():
                    ledger.settle({resource: change}, node.id, check_reserved=False)
                    alloc["settled"][resource] = alloc["settled"].get(resource, 0) + change
                if delta:
                    self._active_journal.append("budget_settled", node_id=node.id, amount=delta, scope="child")
                if result.status == "completed":
                    unused = {}
                    for resource, total in alloc["envelope"].items():
                        outstanding = total - alloc["settled"].get(resource, 0) - alloc["released"].get(resource, 0)
                        if outstanding > 0:
                            unused[resource] = outstanding
                    if unused:
                        ledger.release(unused, node.id)
                        for resource, amount in unused.items():
                            alloc["released"][resource] = alloc["released"].get(resource, 0) + amount
                        self._active_journal.append("budget_released", node_id=node.id, amount=unused, scope="child")
                return {"status": result.status, "child_status": result.status, "state": result.state, "budget": result.budget,
                        "error": result.stop_reason}
        if config.get("result") is not None: return config["result"]
        return {}

    @staticmethod
    def _normalise(value):
        if isinstance(value, dict) and "writes" in value:
            return value["writes"], value.get("output", value)
        return {}, value if value is not None else {}

    @staticmethod
    def _condition(source, state, inputs, node):
        if isinstance(source, bool): return source
        if not isinstance(source, str): return bool(source)
        try:
            return bool(compile_expr(source).evaluate(state=state.snapshot(), inputs=inputs, node={"id": node.id}))
        except ValueError:
            # Human-readable check labels (for example "citations") are
            # capability checks, not expression source; absent labels pass.
            return bool(state.get(source, True))

    def _result(self, status, state, run_id, journal, reason, outcomes):
        budget = getattr(getattr(self, "_active_ledger", None), "snapshot", lambda: None)()
        return WorkflowResult(status, state.snapshot(), run_id, journal.events, reason, spec_hash(self.spec), outcomes, budget)

    async def replay(self, events, inputs=None, until_seq=None):
        """Replay a journal deterministically without invoking node executors."""
        state = build_state(self.spec, inputs or {})
        journal = Journal(list(events))
        journal.replay_to(state, until_seq)
        return self._result("completed", state, "replay", journal, None, {})

    def fork(self, events, *, at_seq=None):
        """Return an independent journal trajectory from an event prefix."""
        return Journal(list(events)).fork(at_seq=at_seq)

    async def fork_run(self, events, *, at_seq=None, inputs=None, executor=None, run_id="fork", budget_override=None):
        """Execute an independent branch from a journal prefix.

        The parent journal is deep-copied and never mutated. Budget accounting
        is reconstructed from the prefix's budget events; a pending write intent
        without an outcome pauses the branch for review instead of re-executing
        the writer.
        """
        journal = Journal(list(events))
        boundary = len(journal.events) if at_seq is None else at_seq
        if not isinstance(boundary, int) or boundary < 0 or boundary > len(journal.events):
            raise ValueError("fork sequence out of range")
        prefix = journal.fork(at_seq=boundary, run_id=run_id).events
        state = build_state(self.spec, inputs or {})
        Journal(prefix).replay_to(state)
        done = {event.get("activation_id") for event in prefix if event.get("kind") == "node_completed"}
        done.discard(None)
        outcomes = {event["activation_id"]: event.get("outputs", {}) for event in prefix if event.get("kind") == "node_completed" and event.get("activation_id")}
        pending = {event.get("activation_id") for event in prefix if event.get("kind") == "pending_writes"}
        ledger = BudgetLedger(budget_override or self.spec.budget)
        for event in prefix:
            kind, amount = event.get("kind"), event.get("amount", {})
            if kind == "budget_reserved":
                for key, value in amount.items():
                    ledger.reserved[key] = ledger.reserved.get(key, 0) + value
            elif kind == "budget_settled":
                for key, value in amount.items():
                    ledger.used[key] = ledger.used.get(key, 0) + value
                    ledger.reserved[key] = max(0, ledger.reserved.get(key, 0) - value)
            elif kind == "budget_released":
                for key, value in amount.items():
                    ledger.reserved[key] = max(0, ledger.reserved.get(key, 0) - value)
        ledger.reserved = {key: value for key, value in ledger.reserved.items() if value}
        for activation_id in pending:
            if activation_id not in done:
                done.add(activation_id)
                outcomes[activation_id] = {"recovered": True, "needs_review": True}
                self._active_ledger = ledger
                return self._result("paused", state, run_id, Journal(prefix), "pending write requires review", outcomes)
        store = MemoryCheckpointStore()
        store.save(run_id, {"state": state.snapshot(), "done": sorted(done), "outcomes": outcomes,
                            "events": list(prefix), "budget": ledger.snapshot(), "retry_counts": {},
                            "canonical_hash": spec_hash(self.spec)})
        return await Runner(self.spec, store, executor, self.registry).run(inputs, run_id, executor=executor)
