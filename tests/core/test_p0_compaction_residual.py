import json

import pytest

from loom import OpenAICompatibleModel, ScriptedModel, simple_agent, tool
from loom.core import CoreJournal, DeferredRecoveryRequests, ToolRegistry
from loom.core.context import RunContext
from loom.core.loop import AgentLoop
from loom.middleware import MiddlewareStack, SummarizationMiddleware


def _assert_tool_pairs(messages):
    call_ids = {
        call["id"]
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    }
    assert all(
        message.get("tool_call_id") in call_ids
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    )


@pytest.mark.asyncio
async def test_openai_transport_six_tool_calls_keeps_payload_pairs_after_compaction():
    payloads = []

    def transport(_url, payload, _api_key):
        payloads.append(payload)
        if len(payloads) == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": f"call-{index}",
                "type": "function",
                "function": {"name": "echo", "arguments": json.dumps({"value": str(index)})},
            } for index in range(6)]}}]}
        _assert_tool_pairs(payload["messages"])
        return {"choices": [{"message": {"content": "done"}}]}

    @tool(side_effect="read")
    async def echo(value: str) -> str:
        return value

    model = OpenAICompatibleModel(
        base_url="https://example.test/v1", api_key="fixture", model="fixture-model",
        transport=transport, stream=False,
    )
    middleware = MiddlewareStack([
        SummarizationMiddleware(max_messages=100, max_chars=1, tail_messages=6),
    ])
    loop = AgentLoop(model, ToolRegistry([echo]), middleware=middleware)

    result = await loop.run("run six calls")

    assert result.output == "done"
    assert result.stop_reason is None
    assert len(payloads) == 2
    _assert_tool_pairs(loop.messages)


@pytest.mark.asyncio
async def test_read_artifact_evidence_survives_recompaction_once():
    payloads = []
    context = RunContext()
    context.artifacts["artifact-1"] = "needle " + ("x" * 5000)

    def transport(_url, payload, _api_key):
        payloads.append(payload)
        if len(payloads) == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "read-1",
                "type": "function",
                "function": {"name": "read_artifact", "arguments": json.dumps({"artifact_id": "artifact-1"})},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    model = OpenAICompatibleModel(
        base_url="https://example.test/v1", api_key="fixture", model="fixture-model",
        transport=transport, stream=False,
    )
    journal = CoreJournal()
    middleware = MiddlewareStack([
        SummarizationMiddleware(max_messages=100, max_chars=1, tail_messages=0),
    ])
    loop = AgentLoop(
        model, ToolRegistry([]), context=context, middleware=middleware, journal=journal,
    )

    result = await loop.run("retrieve evidence")

    assert result.output == "done"
    assert result.stop_reason is None
    assert sum(
        event["kind"] == "tool_outcome" and event["call_id"].startswith("read_artifact:")
        for event in journal.events
    ) == 1
    assert any("needle" in str(message.get("content", "")) for message in payloads[1]["messages"])
    _assert_tool_pairs(loop.messages)


@pytest.mark.asyncio
async def test_recovery_resume_writes_assistant_tool_call_pair():
    @tool(side_effect="write")
    async def publish(value: str) -> str:
        return value

    journal = CoreJournal()
    journal.intent("publish:[('value', 'x')]", "publish", {"value": "x"}, "write")
    agent = simple_agent(
        model=ScriptedModel([{"tool_call": {"name": "publish", "arguments": {"value": "x"}}}, "done"]),
        tools=[publish], journal=journal,
    )

    paused = await agent.run("recover")
    assert isinstance(paused, DeferredRecoveryRequests)
    result = await agent.resume(paused.pause_token, approve=True)

    assert result.output == "done"
    assert result.stop_reason is None
    _assert_tool_pairs(agent.loop.messages)
    assistant_calls = [
        call["id"]
        for message in agent.loop.messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    ]
    assert "publish:[('value', 'x')]" in assistant_calls
