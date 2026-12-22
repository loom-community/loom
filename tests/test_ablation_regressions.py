"""Regression: ablation defects 2026-12-21."""
import asyncio

from loom import Budget, ScriptedModel, tool
from loom.harness import simple_agent
from loom.middleware import SummarizationMiddleware


def test_approved_exact_payload_not_redeferred():
    @tool(side_effect="write", requires_approval=True)
    async def write_note(text: str) -> str:
        """Write a note."""
        return f"wrote {text}"
    model = ScriptedModel([
        {"tool_call": {"name": "write_note", "arguments": {"text": "a"}}},
        {"tool_call": {"name": "write_note", "arguments": {"text": "a"}}},
        {"text": "done"},
    ])
    agent = simple_agent(model=model, tools=[write_note], budget=Budget(steps=20))
    first = asyncio.run(agent.run("write a twice"))
    assert getattr(first, "pause_token", None)
    second = asyncio.run(agent.resume(first.pause_token, approve=True))
    assert "done" in str(getattr(second, "output", second))


def test_summarization_protects_first_user_instruction():
    seen = {}
    class Req:
        def __init__(self): self.messages = (
            [{"role": "user", "content": "TASK: find vault code"}]
            + [{"role": "tool", "content": "x" * 500} for _ in range(10)]
            + [{"role": "user", "content": "continue"}])
    class Ctx:
        def __init__(self): self.values = {}
    async def call(req):
        seen["messages"] = list(req.messages); return "ok"
    mw = SummarizationMiddleware(max_messages=4, max_chars=1000, tail_messages=1)
    asyncio.run(mw.on_model_call(Ctx(), Req(), call))
    contents = [str(m.get("content", "")) for m in seen["messages"]]
    assert any("TASK: find vault code" in c for c in contents)


def test_offloaded_history_readable_via_tool():
    mw = SummarizationMiddleware()
    key = mw.store.put([{"role": "tool", "content": "needle"}])
    tool = mw.tools[0]
    assert tool.name == "read_offloaded_history"
    assert asyncio.run(tool.call(key=key))[0]["content"] == "needle"
