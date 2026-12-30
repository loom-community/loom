"""Agent loop: model turns, validated tool execution, and structured stops."""
import asyncio
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from typing import Any

from .budget import UsageLedger
from .context import RunContext
from .errors import BudgetExceeded, InvalidToolArguments, PolicyDenied
from .middleware import MiddlewareStack
from .model import Model, ModelRequest
from .policy import Policy
from .registry import ToolRegistry
from .types import Action, StopReason


@dataclass
class CoreJournal:
    """Append-only journal for intents, outcomes, branches, and approvals."""
    events: list[dict[str, Any]] = field(default_factory=list)
    secret: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    sink: Any = field(default=None, repr=False)  # callable(event) -> persist (e.g. Postgres)

    def append(self, kind: str, **data):
        event = {"seq": len(self.events), "kind": kind, **data}
        self.events.append(event)
        if self.sink is not None:
            self.sink(event)
        return event

    def fork(self, *, at: int | None = None) -> "CoreJournal":
        """Create a child trajectory without mutating this journal."""
        prefix = self.events if at is None else self.events[:at]
        child = CoreJournal.restore(prefix, secret=self.secret)
        child.append("fork", parent_seq=len(prefix), parent_digest=self.digest())
        return child

    def digest(self) -> str:
        payload = json.dumps(self.events, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def sign(self, payload: str) -> str:
        return hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()

    def issue_token(self, payload: str) -> str:
        return f"{payload}.{self.sign(payload)}"

    def verify(self, payload: str, signature: str) -> bool:
        return hmac.compare_digest(self.sign(payload), signature)

    def verify_token(self, token: str, *, now: float | None = None, max_age_s: float | None = None) -> bool:
        try:
            payload, signature = token.rsplit(".", 1)
        except ValueError:
            return False
        if not self.verify(payload, signature):
            return False
        if max_age_s is not None:
            try:
                issued = float(payload.rsplit(":", 1)[1])
            except (ValueError, IndexError):
                return False
            import time
            if (time.time() if now is None else now) - issued > max_age_s:
                return False
        return True

    def intent(self, call_id: str, name: str, args: dict[str, Any], side_effect: str):
        return self.append("tool_intent", call_id=call_id, name=name, args=args, side_effect=side_effect)

    def outcome(self, call_id: str, output: Any):
        return self.append("tool_outcome", call_id=call_id, output=output)

    def outcome_for(self, call_id: str):
        return next((e for e in self.events if e["kind"] == "tool_outcome" and e["call_id"] == call_id), None)

    def unfinished_intent_for(self, call_id: str):
        """Return the latest intent when no outcome or recovery rejection resolved it."""
        intent = next(
            (event for event in reversed(self.events)
             if event["kind"] == "tool_intent" and event["call_id"] == call_id),
            None,
        )
        if intent is None or self.outcome_for(call_id) is not None:
            return None
        rejected = next(
            (event for event in self.events
             if event["kind"] == "tool_recovery_rejected" and event["call_id"] == call_id),
            None,
        )
        return None if rejected is not None else intent

    def completed_calls(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Return completed intent/outcome pairs in intent order."""
        pairs = []
        for intent in (event for event in self.events if event["kind"] == "tool_intent"):
            outcome = self.outcome_for(intent["call_id"])
            if outcome is not None:
                pairs.append((intent, outcome))
        return pairs

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self.events]

    @classmethod
    def restore(cls, events: list[dict[str, Any]], *, secret: bytes | None = None):
        return cls([dict(event) for event in events], secret=secret if secret is not None else secrets.token_bytes(32))

    def pending_approvals(self):
        return [event for event in self.events if event["kind"] == "approval_pending"]

    def pending_recoveries(self):
        resolved = {
            event["token"] for event in self.events
            if event["kind"] == "recovery_confirmation_resolved"
        }
        return [
            event for event in self.events
            if event["kind"] == "recovery_confirmation_pending"
            and event["token"] not in resolved
        ]

@dataclass(frozen=True)
class DeferredToolRequest:
    name: str
    validated_args: dict[str, Any]
    action: Action
    call_id: str = field(default_factory=lambda: __import__("uuid").uuid4().hex)

@dataclass(frozen=True)
class DeferredToolRequests:
    requests: list[DeferredToolRequest]
    validated_args: list[dict[str, Any]]
    pause_token: str
    resume: Any = None


@dataclass(frozen=True)
class RecoveryConfirmation:
    call_id: str
    tool_name: str
    arguments_summary: str


@dataclass(frozen=True)
class DeferredRecoveryRequests:
    requests: list[RecoveryConfirmation]
    pause_token: str
    resume: Any = None


@dataclass(frozen=True)
class OutcomeDifference:
    path: str
    expected: Any
    actual: Any
    kind: str


@dataclass(frozen=True)
class LiveRerunComparison:
    call_id: str
    tool_name: str
    equal: bool
    expected: Any
    actual: Any
    differences: tuple[OutcomeDifference, ...] = ()


@dataclass(frozen=True)
class LiveRerunReport:
    comparisons: tuple[LiveRerunComparison, ...]

    @property
    def equal(self) -> bool:
        return all(item.equal for item in self.comparisons)


@dataclass
class LoopResult:
    output: str = ""
    usage: Any = None
    stop_reason: StopReason | None = None
    events: tuple[Any, ...] = ()

class AgentLoop:
    def __init__(self, model: Model, registry: ToolRegistry, *, policy: Policy | None = None,
                 ledger: UsageLedger | None = None, context: RunContext | None = None,
                 middleware: MiddlewareStack | None = None, journal: CoreJournal | None = None,
                 output_validator=None, output_retries: int = 2, prepare=None,
                 continue_on_tool_error: bool = False):
        self.model, self.registry = model, registry
        self.policy, self.ledger = policy or Policy(), ledger or UsageLedger(__import__('loom').Budget()),
        self.context, self.middleware = context or RunContext(), middleware or MiddlewareStack()
        self.journal = journal or CoreJournal()
        self.output_validator = output_validator
        self.output_retries = output_retries
        self.prepare = prepare
        self.continue_on_tool_error = continue_on_tool_error
        self.messages: list[dict[str, Any]] = []
        if "read_artifact" not in {t.name for t in self.registry._tools.values()}:
            from .tools import Tool
            def read_artifact(artifact_id: str, offset: int = 0, limit: int = 4000):
                value = self.context.artifacts.get(artifact_id)
                if value is None:
                    return {"error": "unknown_artifact_id", "artifact_id": artifact_id}
                text = value if isinstance(value, str) else repr(value)
                chunk = text[offset:offset + min(limit, 3500)]
                return f"[artifact {artifact_id} offset={offset} total={len(text)}]\n{chunk}"
            self.registry.add(Tool(
                "read_artifact",
                "Read a chunk of an offloaded tool-result artifact by artifact_id (offset/limit paging).",
                read_artifact, side_effect="read", preserve_context=True,
                schema={"type": "object",
                        "properties": {"artifact_id": {"type": "string"},
                                       "offset": {"type": "integer"},
                                       "limit": {"type": "integer"}},
                        "required": ["artifact_id"]}))
        self._pending: dict[str, list[DeferredToolRequest]] = {}
        self._pending_recovery: dict[str, list[DeferredToolRequest]] = {}
        self._turn = 0
        self._steering: asyncio.Queue[str] = asyncio.Queue()
        self._follow_up: asyncio.Queue[str] = asyncio.Queue()

    async def steer(self, message: str):
        await self._steering.put(message)

    async def follow_up(self, message: str):
        await self._follow_up.put(message)

    async def run(self, prompt: str) -> LoopResult | DeferredToolRequests | DeferredRecoveryRequests:
        self.context.emit("agent", "run_started", prompt=prompt)
        await self.middleware.before_run(self.context, prompt)
        self.messages.append({"role": "user", "content": prompt})
        self.context.emit("message", "user", content=prompt)
        try:
            result = await self._run_with_budget()
        except BudgetExceeded as exc:
            result = self._stopped(exc.stop_reason)
        except PolicyDenied as exc:
            result = self._stopped(StopReason(code="policy_denied", message=exc.reason))
        except Exception as exc:
            from .errors import ToolFailed
            if isinstance(exc, ToolFailed):
                result = self._stopped(StopReason(code="tool_failed", message=str(exc)))
            else:
                raise
        await self.middleware.after_run(self.context, result)
        return result

    async def live_rerun(self) -> LiveRerunReport:
        """Actually rerun every completed journal call and compare its outcome."""
        comparisons = []
        for intent, outcome in self.journal.completed_calls():
            tool = self.registry.get(intent["name"])
            actual = self.context.offload(await tool.call(**dict(intent["args"])))
            differences = tuple(_outcome_differences(outcome["output"], actual))
            comparisons.append(LiveRerunComparison(
                call_id=intent["call_id"], tool_name=tool.name,
                equal=not differences, expected=outcome["output"], actual=actual,
                differences=differences,
            ))
        report = LiveRerunReport(tuple(comparisons))
        self.journal.append(
            "live_rerun_comparison", equal=report.equal,
            comparisons=[{
                "call_id": item.call_id, "tool_name": item.tool_name, "equal": item.equal,
                "differences": [difference.__dict__ for difference in item.differences],
            } for item in report.comparisons],
        )
        return report

    async def resume(self, token: str, *, approve: bool, reason: str = "") -> LoopResult | DeferredToolRequests | DeferredRecoveryRequests:
        if self._verify_recovery_token(token):
            return await self._resume_recovery(token, approve=approve, reason=reason)
        if not self._verify_pause_token(token):
            self.journal.append("replan", reason="invalid_or_expired_resume_token")
            return self._stopped(StopReason(code="resume_token_invalid", message="resume token invalid or expired"))
        pending = self._pending.pop(token, None)
        if pending is None:
            record = next((event for event in self.journal.pending_approvals() if event.get("token") == token), None)
            if record is None:
                raise KeyError(f"unknown pause token: {token}")
            pending = []
            for item in record["requests"]:
                tool = self.registry.get(item["name"])
                args = tool.validate_args(dict(item["validated_args"]))
                pending.append(DeferredToolRequest(tool.name, args, Action(kind="tool", name=tool.name, args={**args, "side_effect": tool.side_effect})))
        try:
            if not approve:
                self.journal.append("replan", reason=reason or "approval_rejected", requests=[item.name for item in pending])
                self.messages.extend({"role": "tool", "content": f"rejected: {reason}"} for _ in pending)
            else:
                for item in pending:
                    self.policy.approve(item.action)
                outputs = await self._execute(pending)
                self.messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": item.call_id, "type": "function",
                     "function": {"name": item.name, "arguments": __import__("json").dumps(item.validated_args)}}
                    for item in pending]})
                self.messages.extend(self._tool_message(item, x)
                                     for item, x in zip(pending, outputs))
            result = await self._run_with_budget()
        except BudgetExceeded as exc:
            result = self._stopped(exc.stop_reason)
        except PolicyDenied as exc:
            result = self._stopped(StopReason(code="policy_denied", message=exc.reason))
        except Exception as exc:
            from .errors import ToolFailed
            if isinstance(exc, ToolFailed):
                result = self._stopped(StopReason(code="tool_failed", message=str(exc)))
            else:
                raise
        await self.middleware.after_run(self.context, result)
        return result

    async def _run_with_budget(self) -> LoopResult | DeferredToolRequests | DeferredRecoveryRequests:
        timeout = self.ledger.budget.wall_s
        if timeout is None:
            return await self._run_loop()
        try:
            return await asyncio.wait_for(self._run_loop(), timeout=timeout)
        except TimeoutError as exc:
            raise BudgetExceeded(StopReason(code="wall_time_exceeded", message="wall-time budget exceeded")) from exc

    async def _run_loop(self) -> LoopResult | DeferredToolRequests | DeferredRecoveryRequests:
        while True:
            self._turn += 1
            self.context.emit("turn", "started", number=self._turn)
            while not self._steering.empty():
                self.messages.append({"role": "user", "content": await self._steering.get()})
            self.ledger.reserve_step()
            if self.prepare is not None:
                prepared = self.prepare(self.messages, self.registry.schemas(), terminal=False)
                if hasattr(prepared, "__await__"):
                    prepared = await prepared
                if prepared is not None:
                    self.messages, schemas = prepared
                else:
                    schemas = self.registry.schemas()
            else:
                schemas = self.registry.schemas()
            request = ModelRequest(self.messages, schemas)
            await self.middleware.before_model(self.context, request)
            async def complete(req):
                events = []
                async for event in self.model.complete(req):
                    events.append(event)
                    if event.kind == "text" and event.text:
                        self.context.emit("message", "text", text=event.text)
                    elif event.kind == "tool_call":
                        self.context.emit("tool", "args", name=event.tool_name, args=event.tool_args)
                return events
            try:
                events = await self.middleware.model_call(self.context, request, complete)
            except InvalidToolArguments as exc:
                self.messages.append({"role": "user", "content": (
                    f"ModelRetry: tool arguments were not valid JSON ({exc}). "
                    "Re-emit the tool call with valid JSON arguments."
                )})
                continue
            for event in events:
                if event.input_tokens or event.output_tokens or event.cost:
                    self.ledger.add_tokens(event.input_tokens, event.output_tokens)
                    self.ledger.usage.cost += event.cost
            await self.middleware.after_model(self.context, events)
            calls = [e for e in events if e.kind == "tool_call"]
            if not calls and any(e.kind == "exhausted" for e in events):
                return self._stopped(StopReason(code="model_exhausted", message="scripted model exhausted"))
            if calls:
                pending: list[DeferredToolRequest] = []
                immediate: list[DeferredToolRequest] = []
                for event in calls:
                    tool = self.registry.get(event.tool_name or "")
                    try:
                        args = tool.validate_args(dict(event.tool_args))
                    except ValueError as exc:
                        self.messages.append({"role": "tool", "content": f"ModelRetry: {exc}"})
                        continue
                    action = Action(kind="tool", name=tool.name, args={**args, "side_effect": tool.side_effect})
                    policy_decision = self.policy.check(action)
                    if policy_decision == "deny":
                        raise PolicyDenied(f"tool denied: {tool.name}")
                    decision = "require_approval" if tool.requires_approval and not self.policy.is_approved(action) else policy_decision
                    item = DeferredToolRequest(tool.name, args, action, call_id=event.call_id or __import__("uuid").uuid4().hex)
                    (pending if decision == "require_approval" else immediate).append(item)
                if pending:
                    token = self._issue_pause_token()
                    self._pending[token] = pending
                    self.journal.append("approval_pending", token=token, requests=[{"name": x.name, "validated_args": x.validated_args} for x in pending])
                    for item in pending:
                        self.context.emit("tool", "approval_required", name=item.name, validated_args=item.validated_args)
                    return DeferredToolRequests(pending, [p.validated_args for p in pending], token, self.resume)
                recovery = self._defer_unfinished_writes(immediate)
                if recovery is not None:
                    return recovery
                outputs = await self._execute(immediate)
                self.messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": item.call_id, "type": "function",
                     "function": {"name": item.name, "arguments": __import__("json").dumps(item.validated_args)}}
                    for item in immediate]})
                self.messages.extend(self._tool_message(item, x)
                                     for item, x in zip(immediate, outputs))
                continue
            text = "".join(e.text for e in events if e.kind == "text")
            if text and (not self.messages or self.messages[-1] != {"role": "assistant", "content": text}):
                self.messages.append({"role": "assistant", "content": text})
            while not self._follow_up.empty():
                self.messages.append({"role": "user", "content": await self._follow_up.get()})
                continue
            if text:
                self.context.emit("message", "text", text=text)
            if self.output_validator is not None:
                try:
                    validated = self.output_validator(text)
                    if hasattr(validated, "__await__"): validated = await validated
                    await self._prepare_terminal()
                    return LoopResult(output=validated, usage=self.ledger.usage, events=self.context.events.events)
                except Exception as exc:
                    if self.output_retries <= 0:
                        return self._stopped(StopReason(code="structured_output_invalid", message=str(exc)))
                    self.output_retries -= 1
                    self.messages.append({"role": "user", "content": f"Structured output validation failed: {exc}. Retry."})
                    continue
            await self._prepare_terminal()
            result = LoopResult(output=text, usage=self.ledger.usage, events=self.context.events.events)
            return result

    async def _prepare_terminal(self):
        if self.prepare is None:
            return
        terminal = self.prepare(self.messages, [], terminal=True)
        if hasattr(terminal, "__await__"):
            terminal = await terminal
        if terminal is not None:
            self.messages, _ = terminal

    def _stopped(self, reason: StopReason) -> LoopResult:
        return LoopResult(output=reason.message or reason.code, usage=self.ledger.usage,
                          stop_reason=reason, events=self.context.events.events)

    def _defer_unfinished_writes(
        self, items: list[DeferredToolRequest],
    ) -> DeferredRecoveryRequests | None:
        pending = []
        for item in items:
            tool = self.registry.get(item.name)
            call_id = _call_id(item.name, item.validated_args)
            if (
                tool.side_effect != "read"
                and not tool.idempotent
                and self.journal.unfinished_intent_for(call_id) is not None
            ):
                pending.append(item)
        if not pending:
            return None
        token = self._issue_recovery_token()
        self._pending_recovery[token] = pending
        confirmations = [
            RecoveryConfirmation(
                _call_id(item.name, item.validated_args), item.name,
                _arguments_summary(item.validated_args),
            )
            for item in pending
        ]
        self.journal.append(
            "recovery_confirmation_pending", token=token,
            requests=[{
                "call_id": item.call_id, "name": item.tool_name,
                "validated_args": request.validated_args,
                "arguments_summary": item.arguments_summary,
            } for item, request in zip(confirmations, pending, strict=True)],
        )
        return DeferredRecoveryRequests(confirmations, token, self.resume)

    async def _resume_recovery(
        self, token: str, *, approve: bool, reason: str,
    ) -> LoopResult | DeferredToolRequests | DeferredRecoveryRequests:
        pending = self._pending_recovery.pop(token, None)
        if pending is None:
            record = next(
                (event for event in self.journal.pending_recoveries()
                 if event.get("token") == token),
                None,
            )
            if record is None:
                raise KeyError(f"unknown recovery token: {token}")
            pending = []
            for request in record["requests"]:
                tool = self.registry.get(request["name"])
                args = tool.validate_args(dict(request["validated_args"]))
                pending.append(DeferredToolRequest(
                    tool.name, args,
                    Action(kind="tool", name=tool.name, args={**args, "side_effect": tool.side_effect}),
                    call_id=request["call_id"],
                ))
        if approve:
            paired = [DeferredToolRequest(
                item.name, item.validated_args, item.action,
                call_id=_call_id(item.name, item.validated_args),
            ) for item in pending]
            outputs = await self._execute(paired)
            self.messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": item.call_id, "type": "function",
                 "function": {"name": item.name, "arguments": json.dumps(item.validated_args)}}
                for item in paired]})
            self.messages.extend(self._tool_message(item, output)
                                 for item, output in zip(paired, outputs))
        else:
            for item in pending:
                call_id = _call_id(item.name, item.validated_args)
                self.journal.append(
                    "tool_recovery_rejected", call_id=call_id, name=item.name,
                    reason=reason or "recovery_rejected",
                )
                self.messages.append({
                    "role": "tool", "content": f"recovery rejected: {reason or 'rejected'}",
                })
        self.journal.append(
            "recovery_confirmation_resolved", token=token,
            decision="approved" if approve else "rejected",
        )
        result = await self._run_with_budget()
        await self.middleware.after_run(self.context, result)
        return result

    async def _execute(self, items: list[DeferredToolRequest]) -> list[Any]:
        async def one(item: DeferredToolRequest) -> Any:
            self.ledger.reserve_step(item.name, self.registry.get(item.name).max_calls)
            call_id = _call_id(item.name, item.validated_args)
            prior = self.journal.outcome_for(call_id)
            if prior is not None:
                return prior["output"]
            unfinished = self.journal.unfinished_intent_for(call_id)
            if unfinished is None:
                self.journal.intent(
                    call_id, item.name, item.validated_args,
                    item.action.args.get("side_effect", "read"),
                )
            self.context.emit("tool", "started", name=item.name, args=item.validated_args)
            self.ledger.tool_started[item.name] = __import__("time").monotonic()
            try:
                tool = self.registry.get(item.name)
                timeout = tool.timeout_s if tool.timeout_s is not None else self.ledger.budget.per_tool_wall_s
                kwargs = dict(item.validated_args)
                if getattr(tool, "wants_context", False):
                    kwargs["context"] = self.context
                call = tool.call(**kwargs)
                if timeout is not None:
                    try:
                        result = await asyncio.wait_for(call, timeout=timeout)
                    except TimeoutError as exc:
                        from .errors import BudgetExceeded
                        raise BudgetExceeded(StopReason(code="tool_wall_time_exceeded", message=f"tool wall-time budget exceeded: {item.name}")) from exc
                else:
                    result = await call
            except Exception as exc:
                from .errors import BudgetExceeded, ToolFailed
                if isinstance(exc, BudgetExceeded):
                    raise
                self.journal.append("tool_failure", call_id=call_id, name=item.name, message=str(exc))
                if not self.continue_on_tool_error:
                    raise ToolFailed(item.name, str(exc)) from exc
                envelope = json.dumps({"ok": False, "tool": item.name, "error": str(exc)},
                                      ensure_ascii=False)
                self.journal.outcome(call_id, envelope)
                self.context.emit("tool", "completed", name=item.name,
                                  result=self.context.distill(envelope), raw_result=envelope)
                return envelope
            else:
                result = self.context.offload(result)
                self.journal.outcome(call_id, result)
                self.context.emit("tool", "completed", name=item.name,
                                  result=self.context.distill(result), raw_result=result)
                return result
            finally:
                self.ledger.finish_tool(item.name)
        reads = [item for item in items if item.action.args.get("side_effect") == "read"]
        writes = [item for item in items if item.action.args.get("side_effect") != "read"]
        parallel = [item for item in reads if self.registry.get(item.name).concurrency == "parallel"]
        serial = [item for item in reads if self.registry.get(item.name).concurrency != "parallel"]
        results = list(await asyncio.gather(*(one(item) for item in parallel)))
        # Serial and exclusive tools are deliberately outside the parallel
        # gather.  Exclusive tools therefore never overlap with any other call.
        for item in serial + writes:
            results.append(await one(item))
        return results

    def _tool_message(self, item: DeferredToolRequest, output: Any) -> dict[str, Any]:
        message: dict[str, Any] = {
            "role": "tool", "tool_call_id": item.call_id, "name": item.name,
            "content": str(output),
        }
        if self.registry.get(item.name).preserve_context:
            message["compression_protected"] = True
        return message

    def _issue_pause_token(self) -> str:
        import time
        payload = f"approval:{self.context.make_id()}:{time.time()}"
        return self.journal.issue_token(payload)

    def _issue_recovery_token(self) -> str:
        import time
        payload = f"recovery:{self.context.make_id()}:{time.time()}"
        return self.journal.issue_token(payload)

    def _verify_recovery_token(self, token: str) -> bool:
        if not token.startswith("recovery:") or not self.journal.verify_token(token, max_age_s=3600):
            return False
        record = next(
            (event for event in self.journal.pending_recoveries() if event.get("token") == token),
            None,
        )
        return record is not None or token in self._pending_recovery

    def _verify_pause_token(self, token: str) -> bool:
        if not self.journal.verify_token(token, max_age_s=3600):
            return False
        record = next((event for event in self.journal.pending_approvals() if event.get("token") == token), None)
        return record is not None or token in self._pending


def _call_id(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{sorted(args.items())!r}"


def _arguments_summary(args: dict[str, Any], *, limit: int = 160) -> str:
    serialized = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:12]
    preview = serialized if len(serialized) <= limit else serialized[:limit - 1] + "…"
    return f"{preview} sha256:{digest}"


def _outcome_differences(expected: Any, actual: Any, path: str = "$") -> list[OutcomeDifference]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(expected.keys() | actual.keys(), key=str):
            child = f"{path}.{key}"
            if key not in actual:
                differences.append(OutcomeDifference(child, expected[key], None, "missing"))
            elif key not in expected:
                differences.append(OutcomeDifference(child, None, actual[key], "added"))
            else:
                differences.extend(_outcome_differences(expected[key], actual[key], child))
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        differences = []
        for index in range(max(len(expected), len(actual))):
            child = f"{path}[{index}]"
            if index >= len(actual):
                differences.append(OutcomeDifference(child, expected[index], None, "missing"))
            elif index >= len(expected):
                differences.append(OutcomeDifference(child, None, actual[index], "added"))
            else:
                differences.extend(_outcome_differences(expected[index], actual[index], child))
        return differences
    if expected != actual:
        return [OutcomeDifference(path, expected, actual, "changed")]
    return []
