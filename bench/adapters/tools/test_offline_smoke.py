"""Offline smoke + mutation tests for Lane B adapters.

No upstream benchmark code, no network, no real model. Requires Python
>=3.11 (LOOM uses datetime.UTC) with loom deps (pydantic, openai).
Run:  python3.12 bench/adapters/tools/test_offline_smoke.py
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import scoring  # noqa: E402
from loom_session import LoomSession  # noqa: E402

RESULTS: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    RESULTS.append((name, bool(ok)))
    print(("PASS" if ok else "FAIL"), name)


def scripted(responses):
    from loom.models import ScriptedModel
    return ScriptedModel(responses)


def tool_call(name, arguments):
    return {"tool_call": {"name": name, "arguments": arguments}}


async def deferred_tau2_like() -> None:
    """tau2 shape: internal planning call, then external call, then text;
    second user turn reuses same session (plan + history persist)."""
    from loom.core.tools import Tool

    def dummy(**kwargs):
        raise RuntimeError("external tool must not execute inside LOOM")

    cancel = Tool("cancel_order", "Cancel an order", dummy, side_effect="write",
                  requires_approval=True,
                  schema={"type": "object",
                          "properties": {"order_id": {"type": "string"}},
                          "required": ["order_id"]})
    model = scripted([
        tool_call("write_plan", {"steps": [
            {"id": "1", "title": "cancel order", "status": "in_progress"}]}),
        tool_call("cancel_order", {"order_id": "#W1"}),
        "Your order #W1 has been cancelled.",
        "Anything else?",
    ])
    session = LoomSession("planning", [cancel], system_prompt="POLICY",
                          model=model, defer_all_tools=True)
    kind, payload = await session.next_step(user_text="cancel #W1 please")
    check("deferred: external call surfaced, internal hidden",
          kind == "tool_calls" and payload[0][1] == "cancel_order"
          and payload[0][2] == {"order_id": "#W1"})
    kind, payload = await session.next_step(
        tool_results=[(payload[0][0], '{"status": "cancelled"}')])
    check("deferred: text after tool result",
          kind == "text" and "cancelled" in payload)
    kind, payload = await session.next_step(user_text="thanks")
    check("deferred: second user turn same session", kind == "text")
    roles = [m.get("role") for m in session.agent.loop.messages]
    check("history persists across turns (system+user+tool+user)",
          roles[0] == "system" and roles.count("user") == 2 and "tool" in roles)
    plan_msgs = [m for m in session.agent.loop.messages
                 if str(m.get("content", "")).startswith("[loom:plan]")]
    check("planning state injected and persists", len(plan_msgs) >= 1
          and "cancel order" in plan_msgs[-1]["content"])


async def direct_bfcl_like() -> None:
    """BFCL shape: live backend tool executes inside LOOM, calls recorded."""
    import bfcl_adapter

    class FakeFS:
        def __init__(self):
            self.cwd = "/"
            self.dirs = []
        def cd(self, folder):
            self.cwd = folder
            return f"cwd={folder}"
        def mkdir(self, dir_name):
            self.dirs.append(dir_name)
            return "ok"

    entry = {"id": "multi_turn_base_0", "function": [
        {"name": "cd", "description": "change dir",
         "parameters": {"type": "dict", "properties": {"folder": {"type": "str"}},
                        "required": ["folder"]}},
        {"name": "mkdir", "description": "make dir",
         "parameters": {"type": "dict", "properties": {"dir_name": {"type": "str"}},
                        "required": ["dir_name"]}},
    ]}
    backend = FakeFS()
    recorder: list[str] = []
    tools = bfcl_adapter.build_tools(entry, {"FakeFS": backend}, recorder)
    model = scripted([
        tool_call("cd", {"folder": "document"}),
        tool_call("mkdir", {"dir_name": "temp"}),
        "done",
    ])
    session = LoomSession("simple", tools, model=model)
    out = await session.run_user_turn("move into document and create temp")
    check("direct: backend state mutated live",
          backend.cwd == "document" and backend.dirs == ["temp"])
    check("direct: decoded calls recorded in order",
          recorder == ["cd(folder='document')", "mkdir(dir_name='temp')"])
    check("direct: final text returned", out == "done")
    check("schema conversion dict->object, str->string",
          tools[0].schema["type"] == "object"
          and tools[0].schema["properties"]["folder"]["type"] == "string")


async def summarization_triggers() -> None:
    model = scripted(["ok"] * 30)
    session = LoomSession("summarization", [], model=model)
    for i in range(15):
        await session.run_user_turn(f"turn {i} " + "x" * 500)
    contents = [str(m.get("content", "")) for m in session.agent.loop.messages]
    check("summarization: offload placeholder appears in long session",
          any("offloaded_history" in c or "loom:summary" in c for c in contents))


def main() -> int:
    for name, ok in scoring.mutation_checks():
        check(f"mutation: {name}", ok)
    asyncio.run(deferred_tau2_like())
    asyncio.run(direct_bfcl_like())
    asyncio.run(summarization_triggers())
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
