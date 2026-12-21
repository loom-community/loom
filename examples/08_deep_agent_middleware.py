"""Offline evidence for the deep-agent middleware stack."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

try:
    from examples.model_config import make_model
except ModuleNotFoundError:
    from model_config import make_model
from loom import Budget, deep_agent
from loom.core.loop import CoreJournal
from loom.middleware import SummarizationMiddleware

try:
    from examples.model_config import print_model_mode
except ModuleNotFoundError:
    from model_config import print_model_mode


async def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="loom-example-"))
    (root / "AGENTS.md").write_text("Keep durable notes.")
    (root / ".loom").mkdir()
    (root / ".loom" / "memory.md").write_text("seed memory")
    (root / "local-source.txt").write_text("offline source content")
    child = deep_agent(model=make_model([{"text": "child offline"}]), budget=Budget(steps=2))
    model = make_model([
        {"tool_call": {"name": "write_plan", "arguments": {"steps": [{"id": "p1", "title": "Plan", "status": "in_progress"}]}}},
        {"tool_call": {"name": "write_memory", "arguments": {"content": "updated memory"}}},
        {"text": "done"},
    ])
    print_model_mode(model)
    agent = deep_agent(model=model, workspace=root, subagents=[child], budget=Budget(steps=10))
    result = await agent.run("plan and remember")
    while hasattr(result, "resume"):
        result = await result.resume(result.pause_token, approve=True)
    delegated = await agent.loop.registry.get("agent_delegate").call(task="read")
    long_journal = CoreJournal()
    summarizer = SummarizationMiddleware(max_messages=5, tail_messages=1, journal=long_journal)
    long_agent = deep_agent(model=make_model([{"text": "compacted answer"}]), workspace=root,
                            middleware=[summarizer], budget=Budget(steps=4))
    seeded = [{"role": "system", "content": "[loom:note] protected seed"}]
    seeded += [{"role": "user", "content": f"history-{i}-" + "x" * 40} for i in range(6)]
    long_agent.loop.messages.extend(seeded)
    before = [dict(message) for message in long_agent.loop.messages]
    await long_agent.run("final question")
    after = long_agent.loop.messages
    compacted = [event["kind"] for event in long_journal.events if event["kind"] == "history_compacted"]
    offload_keys = long_agent.loop.context.metadata.get("offloaded_history", [])
    readback = summarizer.store.get(offload_keys[-1]) if offload_keys else []
    expected_middle = before[2:]  # protected seed + first user instruction stay; rest offloaded
    print("plan", [event["kind"] for event in agent.loop.journal.events if event["kind"].startswith("plan_")])
    print("memory", (root / ".loom" / "memory.md").read_text())
    print("compression", compacted)
    print("compression_before", [(m["role"], str(m["content"])[:24]) for m in before])
    print("compression_after", [(m["role"], str(m["content"])[:24]) for m in after])
    print("protected_retained", any(m.get("content") == "[loom:note] protected seed" for m in after))
    print("offload", offload_keys)
    print("offload_readback_equal", readback == expected_middle)
    print("subagent", delegated)
    print("result", result.output)


if __name__ == "__main__":
    asyncio.run(main())
