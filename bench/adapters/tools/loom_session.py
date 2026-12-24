"""LOOM multi-turn session wrapper for tool benchmarks (Lane B).

Core finding (verified by reading src/loom at 597302a):
- Agent.run(prompt) is an autonomous loop: it appends one user message, then
  alternates model calls and internal tool execution until the model returns
  text with no tool calls.
- AgentLoop.messages persists across run() calls on the same Agent instance,
  and middleware objects (planning plan, summarization offload store,
  filesystem) are instance state. So ONE Agent per benchmark session, one
  run() per user turn, preserves history + middleware state across turns.
  Rebuilding the agent per turn would destroy exactly what the ablation
  measures; never do that.
- There is no public system-prompt / history-seeding API. Adapters seed
  agent.loop.messages with the benchmark system prompt before turn 1
  (documented deviation, internal API).
- Tools with requires_approval=True are NOT executed by the loop; run()
  returns DeferredToolRequests. Lane B repurposes this as the step boundary
  for tau2, whose orchestrator must execute tool calls itself so they land
  in the trajectory that the evaluator replays (see tau2_adapter.py).
  Continuation after external execution mirrors AgentLoop.resume's message
  appends and then calls the private AgentLoop._run_loop(); resume() itself
  cannot be used because it would re-execute the tools internally.

Configs (only the middleware stack varies; model/tools/budget identical):
  simple        harness.simple_agent, no middleware
  planning      simple + PlanningMiddleware()
  summarization simple + SummarizationMiddleware()  (LOOM defaults:
                max_messages=20, deterministic hash summary + offload
                store + read_offloaded_history tool; no LLM summarizer)
  deep          harness.deep_agent (planning+filesystem+summarization+
                usage+subagents(empty))
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

CONFIGS = ("simple", "planning", "summarization", "deep")
# Tools owned by LOOM middleware / loop, never by the benchmark. In deferred
# (tau2) mode the adapter executes these itself; benchmark tools are returned
# to the benchmark orchestrator for execution.
INTERNAL_TOOLS = {
    "write_plan", "update_step", "read_offloaded_history", "read_artifact",
    "read_memory", "write_memory",
}


def ensure_loom_on_path(repo_root: str | Path | None = None) -> None:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    src = str(Path(repo_root) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def build_agent(config: str, tools: list, *, model=None, repo_root=None,
                defer_all_tools: bool = False, max_steps: int = 1000):
    """Build one LOOM agent for one benchmark session.

    defer_all_tools=True marks every tool requires_approval so the loop
    pauses at each tool step (tau2 mode). Budget steps is set far above any
    benchmark cap so LOOM budget never binds before the benchmark's own
    step limit; token/wall budgets are left unset for the same reason and
    enforced/recorded by the adapter instead.
    """
    ensure_loom_on_path(repo_root)
    from loom.core.budget import Budget
    from loom.harness import deep_agent, simple_agent
    from loom.middleware import PlanningMiddleware, SummarizationMiddleware
    from loom.models.openai_compatible import OpenAICompatibleModel

    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}, expected one of {CONFIGS}")
    model = model or OpenAICompatibleModel.from_env()
    budget = Budget(steps=max_steps)
    if config == "simple":
        agent = simple_agent(model=model, tools=tools, budget=budget)
    elif config == "planning":
        agent = simple_agent(model=model, tools=tools, budget=budget,
                             middleware=[PlanningMiddleware()])
    elif config == "summarization":
        agent = simple_agent(model=model, tools=tools, budget=budget,
                             middleware=[SummarizationMiddleware()])
    else:
        agent = deep_agent(model=model, tools=tools, budget=budget)
    if defer_all_tools:
        registry = agent.loop.registry
        for name, tool in list(registry._tools.items()):
            if not tool.requires_approval:
                registry._tools[name] = dataclasses.replace(tool, requires_approval=True)
    return agent


class LoomSession:
    """One benchmark session = one LOOM agent, driven turn by turn."""

    def __init__(self, config: str, tools: list, *, system_prompt: str = "",
                 model=None, repo_root=None, defer_all_tools: bool = False):
        self.config = config
        self.agent = build_agent(config, tools, model=model, repo_root=repo_root,
                                 defer_all_tools=defer_all_tools)
        self.defer = defer_all_tools
        self.steps = 0          # model steps observed (ledger delta based)
        self._pending: list | None = None   # deferred requests awaiting results
        self._internal_results: dict[str, Any] = {}
        if system_prompt:
            self.agent.loop.messages.append({"role": "system", "content": system_prompt})

    # -- usage -------------------------------------------------------------
    @property
    def tokens_in(self) -> int:
        return self.agent.loop.ledger.usage.input_tokens

    @property
    def tokens_out(self) -> int:
        return self.agent.loop.ledger.usage.output_tokens

    @property
    def ledger_steps(self) -> int:
        return self.agent.loop.ledger.steps

    # -- direct mode (BFCL): LOOM executes tools internally ----------------
    async def run_user_turn(self, text: str) -> str:
        result = await self.agent.run(text)
        if hasattr(result, "pause_token"):
            raise RuntimeError("unexpected deferred result in direct mode")
        return result.output or ""

    # -- deferred mode (tau2): benchmark executes benchmark tools ----------
    async def next_step(self, user_text: str | None = None,
                        tool_results: list[tuple[str, str]] | None = None):
        """Advance until text output or benchmark tool calls.

        Returns ("text", str) or ("tool_calls", [(call_id, name, args), ...]).
        Internal LOOM tools are executed here and never surfaced.
        """
        if tool_results is not None:
            self._sync_tool_results(tool_results)
            result = await self.agent.loop._run_loop()
        elif user_text is not None:
            result = await self.agent.run(user_text)
        else:
            raise ValueError("pass user_text or tool_results")
        while hasattr(result, "pause_token"):
            requests = list(result.requests)
            internal = [r for r in requests if r.name in INTERNAL_TOOLS]
            external = [r for r in requests if r.name not in INTERNAL_TOOLS]
            for req in internal:
                tool = self.agent.loop.registry.get(req.name)
                try:
                    self._internal_results[req.call_id] = await tool.call(**req.validated_args)
                except Exception as exc:  # surface as tool result, like loop would
                    self._internal_results[req.call_id] = f"Error: {exc}"
            self._pending = requests
            if external:
                return "tool_calls", [(r.call_id, r.name, dict(r.validated_args))
                                      for r in external]
            # Only internal calls: sync them and keep looping in-process.
            self._sync_tool_results([])
            result = await self.agent.loop._run_loop()
        return "text", (result.output or "")

    def _sync_tool_results(self, external_results: list[tuple[str, str]]) -> None:
        """Mirror AgentLoop.resume's message appends without re-executing."""
        if not self._pending:
            raise RuntimeError("tool results received with no pending deferred calls")
        by_id = dict(external_results)
        pending, self._pending = self._pending, None
        self.agent.loop.messages.append({
            "role": "assistant", "content": None,
            "tool_calls": [{"id": r.call_id, "type": "function",
                            "function": {"name": r.name,
                                         "arguments": json.dumps(r.validated_args)}}
                           for r in pending],
        })
        for req in pending:
            if req.call_id in self._internal_results:
                content = str(self._internal_results.pop(req.call_id))
            elif req.call_id in by_id:
                content = by_id[req.call_id]
            else:
                raise RuntimeError(f"missing tool result for {req.name} ({req.call_id})")
            self.agent.loop.messages.append({
                "role": "tool", "tool_call_id": req.call_id,
                "name": req.name, "content": content,
            })


def run_coro(coro, timeout_s: float | None = None):
    async def _wrapped():
        if timeout_s is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=timeout_s)
    return asyncio.run(_wrapped())


class JsonlWriter:
    """Append-only JSONL with the Lane B row schema; fsync per row."""

    FIELDS = ("run_id", "benchmark", "domain", "config", "task_id", "trial",
              "ok", "reward", "tokens_in", "tokens_out", "wall_s", "steps", "err")

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **row: Any) -> dict:
        missing = [f for f in self.FIELDS if f not in row]
        if missing:
            raise ValueError(f"JSONL row missing fields {missing}")
        record = {f: row[f] for f in self.FIELDS}
        record.update({k: v for k, v in row.items() if k not in record})
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            import os
            os.fsync(fh.fileno())
        return record


def timed(fn: Callable):
    start = time.monotonic()
    try:
        return fn(), time.monotonic() - start, None
    except Exception as exc:
        return None, time.monotonic() - start, exc
