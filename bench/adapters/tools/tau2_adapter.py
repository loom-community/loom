"""tau2-bench adapter: LOOM as a tau2 HalfDuplexAgent (Lane B).

Protocol (control inversion, the honest design):
tau2's orchestrator drives the conversation: user simulator -> agent ->
(if tool_calls) environment execution -> agent -> ... -> user simulator.
The evaluator replays the trajectory's tool calls into a fresh environment
and compares DB end-state, so tool calls MUST be returned to the
orchestrator as AssistantMessage(tool_calls=[...]); executing them inside
LOOM and returning only text would make DB check see no writes.

Therefore LOOM runs in deferred mode (loom_session.LoomSession):
- benchmark tools are registered requires_approval=True with dummy bodies,
  so each LOOM model step that wants tools pauses as DeferredToolRequests;
- the adapter returns those calls to tau2, tau2 executes them on the real
  environment and sends ToolMessage(s) back;
- the adapter syncs assistant-tool-call + tool-result messages into LOOM's
  persistent message list (mirroring AgentLoop.resume, minus re-execution)
  and continues the same LOOM loop/middleware instance.
- LOOM-internal tools (write_plan/update_step/read_offloaded_history/
  read_artifact/read_memory/write_memory) are executed by the adapter and
  never surfaced to tau2; a mixed step (internal + benchmark calls) is
  partitioned, internal results are held and synced with the benchmark
  results. Without this, LOOM's loop would drop immediate calls in a
  mixed step (pending branch returns before executing immediate calls).

State across turns: one LoomSession per simulation; messages, planning
plan, summarization offload store and filesystem all persist for the whole
conversation. Domain policy is seeded as the system message before turn 1.

Deviations vs stock tau2 LLMAgent (record in every report):
1. System prompt = domain policy only. Stock LLMAgent wraps policy in its
   AGENT_INSTRUCTION template; exact template text differs by version, so
   Lane B must pin the version and either reuse its template or record
   policy-only as a deviation. Default here: policy-only, flagged.
2. LOOM adds its own system injections per config ([loom:plan],
   [loom:memory], summary placeholders) and internal tools -- that is the
   treatment under test, present in all configs only as configured.
3. Tool argument validation is LOOM's (missing/unknown/type at top level);
   invalid calls produce a ModelRetry tool message inside LOOM and never
   reach tau2, whereas stock agent would surface them to the environment.
4. Journal contains approval_pending events (deferral mechanism reuse);
   continuation uses private AgentLoop._run_loop().
5. User simulator and NL-assertion judge are separate model roles; see
   README.md. Agent tokens recorded here exclude user-sim/judge tokens,
   which the runner must account separately.

This module imports tau2 lazily inside make_agent_class() so that offline
smoke tests and prereg sampling never import upstream code.
"""
from __future__ import annotations

import asyncio
from typing import Any

from loom_session import LoomSession, ensure_loom_on_path


def _loom_tools_from_tau2(tau2_tools: list) -> list:
    """Convert tau2 Tool definitions to LOOM Tools (dummy bodies).

    tau2 tools expose name/description/parameters (OpenAI-style schema) via
    attributes or an openai_schema property depending on version; handle
    both, fail loudly otherwise rather than guessing a schema.
    """
    ensure_loom_on_path()
    from loom.core.tools import Tool

    converted = []
    for t in tau2_tools:
        name = getattr(t, "name", None)
        description = getattr(t, "description", "") or ""
        params = getattr(t, "parameters", None)
        if params is None and hasattr(t, "openai_schema"):
            schema = t.openai_schema
            fn = schema.get("function", schema)
            name = name or fn.get("name")
            description = description or fn.get("description", "")
            params = fn.get("parameters")
        if not name or not isinstance(params, dict):
            raise TypeError(f"cannot extract schema from tau2 tool {t!r}")
        params = dict(params)
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        params.setdefault("required", [])

        def _dummy(**kwargs):  # never executed; tau2 executes the call
            raise RuntimeError("tau2 tool body must not execute inside LOOM")

        converted.append(Tool(name, description, _dummy, side_effect="write",
                              requires_approval=True, schema=params))
    return converted


def make_agent_class(config: str, *, model=None, repo_root=None,
                     per_step_timeout_s: float = 600.0, session_sink=None):
    """Return a tau2 HalfDuplexAgent subclass bound to one LOOM config."""
    from pydantic import BaseModel
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import AssistantMessage, ToolCall

    class LoomTau2State(BaseModel):
        model_config = {"arbitrary_types_allowed": True}
        session: Any = None
        turns: int = 0

    class LoomTau2Agent(HalfDuplexAgent):
        def __init__(self, tools, domain_policy, **kwargs):
            super().__init__(tools=tools, domain_policy=domain_policy)
            self._tools = tools
            self._policy = domain_policy
            self.session: LoomSession | None = None

        def get_init_state(self, message_history=None):
            self.session = LoomSession(
                config, _loom_tools_from_tau2(self._tools),
                system_prompt=self._policy, model=model, repo_root=repo_root,
                defer_all_tools=True)
            if session_sink is not None:
                session_sink.append(self.session)
            return LoomTau2State(session=self.session)

        def generate_next_message(self, message, state):
            session = state.session or self.session
            state.turns += 1
            # message: UserMessage | ToolMessage | MultiToolMessage
            tool_messages = getattr(message, "tool_messages", None)
            if tool_messages is not None:
                results = [(getattr(m, 'tool_call_id', None) or m.id, str(m.content))
                           for m in tool_messages]
                kind, payload = asyncio.run(asyncio.wait_for(
                    session.next_step(tool_results=results),
                    timeout=per_step_timeout_s))
            elif getattr(message, "tool_call_id", None) or (
                    type(message).__name__ == "ToolMessage"
                    and getattr(message, "id", None)):
                cid = getattr(message, "tool_call_id", None) or message.id
                results = [(cid, str(message.content))]
                kind, payload = asyncio.run(asyncio.wait_for(
                    session.next_step(tool_results=results),
                    timeout=per_step_timeout_s))
            else:
                kind, payload = asyncio.run(asyncio.wait_for(
                    session.next_step(user_text=str(message.content)),
                    timeout=per_step_timeout_s))
            if kind == "tool_calls":
                calls = []
                for cid, name, args in payload:
                    try:
                        calls.append(ToolCall(id=cid, name=name, arguments=args))
                    except Exception:
                        calls.append(ToolCall(name=name, arguments=args,
                                              requestor="assistant"))
                return AssistantMessage(role="assistant", content=None,
                                        tool_calls=calls), state
            return AssistantMessage(role="assistant", content=payload,
                                    tool_calls=None), state

    LoomTau2Agent.__name__ = f"LoomTau2Agent_{config}"
    return LoomTau2Agent


def create_agent_factory(config: str, **kwargs):
    """tau2 registry factory signature: create_agent(tools, domain_policy, **kw)."""
    cls = make_agent_class(config, **kwargs)
    return lambda tools, domain_policy, **kw: cls(tools, domain_policy, **kw)
