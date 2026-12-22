"""Migration blockers: streaming, per-user context, journal sink, concurrency."""
import asyncio

from loom import Budget, ScriptedModel, tool
from loom.core.context import RunContext
from loom.core.loop import CoreJournal
from loom.harness import simple_agent


def test_tool_context_injected_not_model_visible():
    seen = {}

    @tool(side_effect="read")
    async def my_records(context, limit: int = 5) -> str:
        """List my records."""
        seen["user_id"] = context.deps["user_id"]
        return "ok"

    assert "context" not in my_records.schema["properties"]
    model = ScriptedModel([
        {"tool_call": {"name": "my_records", "arguments": {"limit": 3}}},
        {"text": "done"},
    ])
    agent = simple_agent(model=model, tools=[my_records], budget=Budget(steps=5),
                         context=RunContext(deps={"user_id": "u-42"}))
    assert asyncio.run(agent.run("list")).output == "done"
    assert seen["user_id"] == "u-42"


def test_journal_sink_persists_events():
    stored = []
    journal = CoreJournal(sink=stored.append)
    @tool(side_effect="read")
    async def ping() -> str:
        """Ping."""
        return "pong"
    agent = simple_agent(model=ScriptedModel([
        {"tool_call": {"name": "ping", "arguments": {}}}, {"text": "hi"}]),
        tools=[ping], budget=Budget(steps=5), journal=journal)
    asyncio.run(agent.run("hello"))
    assert stored and all("seq" in e and "kind" in e for e in stored)


def test_run_stream_yields_live_events():
    async def collect():
        agent = simple_agent(model=ScriptedModel([{"text": "hello"}]), budget=Budget(steps=3))
        return [item async for item in agent.run_stream("hi")]
    items = asyncio.run(collect())
    kinds = [getattr(i, "kind", None) for i in items]
    assert "text" in kinds
    assert items[-1].output == "hello"
