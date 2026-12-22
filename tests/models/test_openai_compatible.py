import asyncio
import json

from loom import Budget, simple_agent, tool
from loom.models import OpenAICompatibleModel


def test_tool_schema_strips_nonstandard_fields():
    captured = {}

    @tool(side_effect="read")
    async def read_tool(record_id: str) -> str:
        """Read a record."""
        return "42"

    def transport(url, payload, key):
        captured.update(payload)
        return {"choices": [{"message": {"content": "42"}}], "usage": {}}

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m",
                                  transport=transport)
    agent = simple_agent(model=model, tools=[read_tool], budget=Budget(steps=3))
    assert asyncio.run(agent.run("read r-1")).output == "42"
    function = captured["tools"][0]["function"]
    assert set(function) == {"name", "description", "parameters"}
    json.dumps(captured)


def test_tool_history_rebuilt_with_call_ids():
    payloads = []
    responses = [
        {"choices": [{"message": {"tool_calls": [{"id": "call_abc", "type": "function",
            "function": {"name": "read_tool", "arguments": "{\"record_id\": \"r-1\"}"}}]}}],
         "usage": {}},
        {"choices": [{"message": {"content": "42"}}], "usage": {}},
    ]

    @tool(side_effect="read")
    async def read_tool(record_id: str) -> str:
        """Read a record."""
        return "42"

    def transport(url, payload, key):
        payloads.append(payload)
        return responses.pop(0)

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m",
                                  transport=transport)
    agent = simple_agent(model=model, tools=[read_tool], budget=Budget(steps=5))
    assert asyncio.run(agent.run("read r-1")).output == "42"
    second = payloads[1]["messages"]
    assistant = next(m for m in second if m.get("tool_calls"))
    assert assistant["tool_calls"][0]["id"] == "call_abc"
    tool_msg = next(m for m in second if m.get("role") == "tool")
    assert tool_msg["tool_call_id"] == "call_abc" and tool_msg["name"] == "read_tool"


def test_sdk_client_handles_text_tool_calls_and_usage():
    class Completions:
        async def create(self, **kwargs):
            assert kwargs["tools"][0]["function"].keys() == {"name", "description", "parameters"}
            assert kwargs.get("stream") is True
            async def chunks():
                yield {"choices": [{"delta": {"content": "do"}}]}
                yield {"choices": [{"delta": {"content": "ne"}}],
                       "usage": {"prompt_tokens": 4, "completion_tokens": 2}}
            return chunks()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    @tool(side_effect="read")
    async def lookup(value: str) -> str:
        """Look up a value."""
        return value

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m", client=Client())
    request = __import__("loom.core.model", fromlist=["ModelRequest"]).ModelRequest(
        [{"role": "user", "content": "hi"}],
        [{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}],
    )
    events = asyncio.run(_collect(model.complete(request)))
    assert [e.text for e in events if e.kind == "text"] == ["do", "ne"]
    usage = next(e for e in events if e.kind == "usage")
    assert usage.input_tokens == 4 and usage.output_tokens == 2


async def _collect(iterator):
    return [event async for event in iterator]
