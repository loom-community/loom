import pytest

from loom.core.loop import CoreJournal
from loom.core.model import ModelRequest
from loom.middleware import OffloadedHistory, SummarizationMiddleware


@pytest.mark.asyncio
async def test_char_threshold_keeps_protected_and_tail_and_inserts_summary():
    journal = CoreJournal()
    middleware = SummarizationMiddleware(max_messages=100, max_chars=40, tail_messages=2, journal=journal)
    request = ModelRequest([
        {"role": "system", "content": "[loom:memory] keep memory"},
        {"role": "user", "content": "middle one"},
        {"role": "assistant", "content": "middle two"},
        {"role": "user", "content": "tail one"},
        {"role": "assistant", "content": "tail two"},
    ])
    async def proceed(req): return req
    await middleware.on_model_call(type("C", (), {"metadata": {}})(), request, proceed)
    contents = [m["content"] for m in request.messages]
    assert contents[0] == "[loom:memory] keep memory"
    assert any("deterministic-offline" in content for content in contents)
    assert contents[-2:] == ["tail one", "tail two"]
    assert any(event["kind"] == "history_compacted" for event in journal.events)


@pytest.mark.asyncio
async def test_summarizer_failure_keeps_original_messages():
    def broken(_): raise RuntimeError("offline failure")
    journal = CoreJournal()
    middleware = SummarizationMiddleware(max_chars=5, tail_messages=0, summarizer=broken, journal=journal)
    original = [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]
    request = ModelRequest(list(original))
    async def proceed(req): return req
    await middleware.on_model_call(type("C", (), {"metadata": {}})(), request, proceed)
    assert request.messages == original
    assert any(event["kind"] == "summarization_failed" for event in journal.events)


def test_offloaded_history_round_trip():
    store = OffloadedHistory()
    key = store.put([{"role": "user", "content": "preserve"}])
    assert store.get(key) == [{"role": "user", "content": "preserve"}]


@pytest.mark.asyncio
async def test_retrieved_history_is_protected_from_recompaction():
    middleware = SummarizationMiddleware(max_messages=100, max_chars=1, tail_messages=0)
    retrieved = {
        "role": "tool",
        "tool_call_id": "retrieval-1",
        "name": "read_offloaded_history",
        "content": "retrieved history: needle",
        "compression_protected": True,
    }
    request = ModelRequest([
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "older context"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "retrieval-1",
                "type": "function",
                "function": {"name": "read_offloaded_history", "arguments": "{}"},
            }],
        },
        retrieved,
        {"role": "user", "content": "follow up"},
    ])

    async def proceed(req):
        return req

    await middleware.on_model_call(type("C", (), {"metadata": {}})(), request, proceed)

    assert request.messages.count(retrieved) == 1
    assert any(message.get("compression_protected") for message in request.messages)


def _assert_tool_results_have_visible_or_offloaded_calls(messages):
    calls = {
        call["id"]
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    }
    assert all(
        message.get("tool_call_id") in calls
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    )


@pytest.mark.asyncio
async def test_tool_tail_keeps_assistant_call_with_tool_result():
    middleware = SummarizationMiddleware(max_messages=100, max_chars=1, tail_messages=3)
    request = ModelRequest([
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "older context"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "lookup", "content": "result"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "latest"},
    ])

    async def proceed(req):
        return req

    await middleware.on_model_call(type("C", (), {"metadata": {}})(), request, proceed)

    _assert_tool_results_have_visible_or_offloaded_calls(request.messages)
    assert any(call["id"] == "call-1" for message in request.messages
               for call in message.get("tool_calls", []))


@pytest.mark.asyncio
async def test_compaction_never_splits_tool_units_in_visible_or_offloaded_history():
    middleware = SummarizationMiddleware(max_messages=100, max_chars=1, tail_messages=6)
    messages = [{"role": "user", "content": "task"}]
    for batch in range(3):
        calls = [{
            "id": f"call-{batch}-{index}",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        } for index in range(6)]
        messages.append({"role": "assistant", "content": None, "tool_calls": calls})
        messages.extend({
            "role": "tool", "tool_call_id": call["id"], "name": "lookup", "content": "result",
        } for call in calls)
        messages.append({"role": "user", "content": f"next-{batch}"})
    request = ModelRequest(messages)

    async def proceed(req):
        return req

    await middleware.on_model_call(type("C", (), {"metadata": {}})(), request, proceed)

    _assert_tool_results_have_visible_or_offloaded_calls(request.messages)
    for segment in middleware.store._store.values():
        _assert_tool_results_have_visible_or_offloaded_calls(segment)
