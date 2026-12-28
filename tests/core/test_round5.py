import asyncio

from loom import OpenAICompatibleModel, PolicyMode, simple_agent, tool
from loom.core.loop import DeferredToolRequests
from loom.models.scripted import ScriptedModel


def test_approval_write_has_zero_calls_until_approved():
    async def run():
        calls = []
        @tool(side_effect="write", requires_approval=True)
        async def write(value: str): calls.append(value); return "ok"
        for approve in (False, True):
            agent = simple_agent(model=ScriptedModel([{"tool_call": {"name": "write", "arguments": {"value": "x"}}}, "done"]), tools=[write])
            pause = await agent.run("write")
            assert isinstance(pause, DeferredToolRequests)
            before = len(calls)
            await agent.resume(pause.pause_token, approve=approve)
            assert len(calls) == before + int(approve)
        denied = await simple_agent(model=ScriptedModel([{"tool_call": {"name": "write", "arguments": {"value": "x"}}}]), tools=[write], policy=PolicyMode.EXPLORE).run("write")
        assert denied.stop_reason.code == "policy_denied"
        assert len(calls) == 1
    asyncio.run(run())


def test_replay_is_deterministic():
    async def run():
        def make():
            return simple_agent(model=ScriptedModel([{"tool_call": {"name": "echo", "arguments": {"value": "x"}}}, "done"]), tools=[echo])
        @tool()
        async def echo(value: str): return value
        results = [await make().run("go") for _ in range(100)]
        assert {(r.output, r.stop_reason.code if r.stop_reason else None, tuple((e.kind, e.text) for e in r.events)) for r in results}.__len__() == 1
    asyncio.run(run())


def test_openai_compatible_adapter_request_and_tool_call():
    async def run():
        seen = {}
        def transport(url, payload, key):
            seen.update(url=url, payload=payload, key=key)
            return {"choices": [{"message": {"tool_calls": [{"function": {"name": "echo", "arguments": '{"value":"x"}'}}]}}], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}
        model = OpenAICompatibleModel(base_url="https://example.test/v1", api_key="secret", model="m", transport=transport)
        from loom.core.model import ModelRequest
        events = [e async for e in model.complete(ModelRequest([{"role": "user", "content": "hi"}], [{"name": "echo"}]))]
        assert events[0].tool_name == "echo" and events[0].tool_args == {"value": "x"}
        assert seen["url"] == "https://example.test/v1/chat/completions" and seen["payload"]["tools"][0]["type"] == "function"
    asyncio.run(run())


def test_openai_adapter_requires_key(monkeypatch):
    monkeypatch.delenv("LOOM_MODEL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async def run():
        try:
            [e async for e in OpenAICompatibleModel(base_url="x", api_key=None, model="m").complete(__import__("loom.core.model", fromlist=["ModelRequest"]).ModelRequest([]))]
        except ValueError as exc: assert "api_key" in str(exc)
        else: assert False
    asyncio.run(run())
