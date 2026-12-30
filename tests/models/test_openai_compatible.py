import asyncio
import json

import pytest

from loom import Budget, simple_agent, tool
from loom.core.errors import InvalidToolArguments, VisionNotSupported
from loom.core.model import ModelRequest
from loom.models import OpenAICompatibleModel
from loom.models import openai_compatible as adapter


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


@pytest.mark.parametrize("image_url", [
    "https://example.test/image.png",
    "data:image/png;base64,PRIVATE_BYTES",
])
def test_multimodal_content_parts_are_mapped_without_redaction(image_url):
    captured = {}

    def transport(url, payload, key):
        captured.update(payload)
        return {"choices": [{"message": {"content": "seen"}}], "usage": {}}

    parts = [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="vision",
                                  transport=transport)
    events = asyncio.run(_collect(model.complete(ModelRequest([{"role": "user", "content": parts}]))))
    assert events[0].text == "seen"
    assert captured["messages"][0]["content"] is parts


def test_explicitly_non_visual_model_rejects_image_parts_without_echoing_data():
    secret_data = "data:image/png;base64,DO_NOT_ECHO"
    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="text",
                                  supports_vision=False)
    with pytest.raises(VisionNotSupported, match="does not support image") as exc_info:
        asyncio.run(_collect(model.complete(ModelRequest([
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": secret_data}}]}
        ]))))
    assert secret_data not in str(exc_info.value)


def test_image_tool_history_does_not_leak_images_keys_or_binary_to_journal(monkeypatch, capsys):
    secret_key = "provider-key-never-log"
    image_data = "data:image/png;base64,PRIVATE_BYTES"
    responses = [
        {"choices": [{"message": {"tool_calls": [{"id": "call_image", "type": "function",
            "function": {"name": "lookup", "arguments": "{\"value\": \"image\"}"}}]}}], "usage": {}},
        {"choices": [{"message": {"content": "done"}}], "usage": {}},
    ]

    @tool(side_effect="read")
    async def lookup(value: str) -> str:
        """Look up a value."""
        return value

    def transport(url, payload, key):
        return responses.pop(0)

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key=secret_key, model="vision",
                                  transport=transport)
    agent = simple_agent(model=model, tools=[lookup], budget=Budget(steps=5))
    agent.loop.messages.append({"role": "user", "content": [
        {"type": "text", "text": "use lookup"},
        {"type": "image_url", "image_url": {"url": image_data}},
    ]})
    assert asyncio.run(agent.run("continue")).output == "done"
    assert any(message.get("tool_calls") for message in agent.loop.messages)
    serialized = json.dumps(agent.loop.journal.snapshot(), default=str)
    assert "PRIVATE_BYTES" not in serialized and secret_key not in serialized
    output = capsys.readouterr()
    assert "PRIVATE_BYTES" not in output.out + output.err
    assert secret_key not in output.out + output.err


MALFORMED_ARGS = '{"value": "ok"}, {"value": "ok"}]}'


def _stream_client(responses):
    """Client yielding one scripted delta-chunk sequence per model call."""
    class Completions:
        async def create(self, **kwargs):
            chunks = responses.pop(0)

            async def stream():
                for chunk in chunks:
                    yield chunk
            return stream()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    return Client()


def _tool_call_chunks(arguments, *, name="lookup", call_id="call_1"):
    return [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": call_id, "function": {"name": name, "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": arguments}}]}}]},
    ]


def test_streamed_malformed_tool_arguments_raise_structured_error():
    model = OpenAICompatibleModel(
        base_url="https://x/v1", api_key="k", model="m",
        client=_stream_client([_tool_call_chunks(MALFORMED_ARGS)]),
    )
    request = __import__("loom.core.model", fromlist=["ModelRequest"]).ModelRequest(
        [{"role": "user", "content": "hi"}],
        [{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}],
    )

    with pytest.raises(InvalidToolArguments) as caught:
        asyncio.run(_collect(model.complete(request)))

    assert caught.value.tool_name == "lookup"


def test_non_streamed_malformed_tool_arguments_raise_structured_error():
    def transport(url, payload, key):
        return {"choices": [{"message": {"tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": MALFORMED_ARGS}}]}}], "usage": {}}

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m",
                                  transport=transport)
    request = __import__("loom.core.model", fromlist=["ModelRequest"]).ModelRequest(
        [{"role": "user", "content": "hi"}],
        [{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}],
    )

    with pytest.raises(InvalidToolArguments):
        asyncio.run(_collect(model.complete(request)))


def test_malformed_tool_arguments_retry_without_running_the_tool():
    seen = []

    @tool(side_effect="write")
    async def lookup(value: str) -> str:
        """Look up a value."""
        seen.append(value)
        return value

    model = OpenAICompatibleModel(
        base_url="https://x/v1", api_key="k", model="m",
        client=_stream_client([
            _tool_call_chunks(MALFORMED_ARGS),
            _tool_call_chunks('{"value": "ok"}', call_id="call_2"),
            [{"choices": [{"delta": {"content": "done"}}]}],
        ]),
    )
    agent = simple_agent(model=model, tools=[lookup], budget=Budget(steps=6))

    result = asyncio.run(agent.run("look it up"))

    assert result.stop_reason is None
    assert result.output == "done"
    assert seen == ["ok"]


def test_repeated_malformed_tool_arguments_stop_at_step_budget():
    seen = []

    @tool(side_effect="write")
    async def lookup(value: str) -> str:
        """Look up a value."""
        seen.append(value)
        return value

    model = OpenAICompatibleModel(
        base_url="https://x/v1", api_key="k", model="m",
        client=_stream_client([_tool_call_chunks(MALFORMED_ARGS) for _ in range(4)]),
    )
    agent = simple_agent(model=model, tools=[lookup], budget=Budget(steps=2))

    result = asyncio.run(agent.run("look it up"))

    assert result.stop_reason is not None
    assert result.stop_reason.code == "steps_exceeded"
    assert seen == []


def _recording_client_factory(instances, responses=None):
    class Completions:
        async def create(self, **kwargs):
            if responses is not None:
                chunks_for_call = responses.pop(0)

                async def scripted():
                    for chunk in chunks_for_call:
                        yield chunk
                return scripted()

            async def chunks():
                yield {"choices": [{"delta": {"content": "hi"}}]}
            return chunks()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

        def __init__(self, **kwargs):
            self.closed = 0
            instances.append(self)

        async def close(self):
            self.closed += 1

    return Client


def _text_request():
    return __import__("loom.core.model", fromlist=["ModelRequest"]).ModelRequest(
        [{"role": "user", "content": "hi"}], [])


def test_owned_streaming_client_is_closed(monkeypatch):
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _recording_client_factory(instances))
    model = adapter.OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m")

    asyncio.run(_collect(model.complete(_text_request())))

    assert [instance.closed for instance in instances] == [1]


def test_owned_client_is_closed_even_when_arguments_are_malformed(monkeypatch):
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _recording_client_factory(
        instances, [_tool_call_chunks(MALFORMED_ARGS)]))
    model = adapter.OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m")

    with pytest.raises(InvalidToolArguments):
        asyncio.run(_collect(model.complete(_text_request())))

    assert [instance.closed for instance in instances] == [1]


def test_injected_client_is_left_open(monkeypatch):
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _recording_client_factory(instances))
    injected = _recording_client_factory([])()
    model = adapter.OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m",
                                          client=injected)

    asyncio.run(_collect(model.complete(_text_request())))

    assert injected.closed == 0
    assert instances == []


def test_streaming_requests_include_usage_by_default():
    captured = {}

    class Completions:
        async def create(self, **kwargs):
            captured.update(kwargs)

            async def chunks():
                yield {"choices": [{"delta": {"content": "hi"}}]}
            return chunks()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    model = OpenAICompatibleModel(base_url="https://x/v1", api_key="k", model="m",
                                  client=Client())
    asyncio.run(_collect(model.complete(_text_request())))
    assert captured["stream"] is True
    assert captured["stream_options"] == {"include_usage": True}


def test_streaming_final_usage_chunk_reaches_loop_result():
    from loom.harness import simple_agent

    @tool(side_effect="read")
    async def lookup(value: str) -> str:
        """Look up a value."""
        return value

    model = OpenAICompatibleModel(
        base_url="https://x/v1", api_key="k", model="m",
        client=_stream_client([
            _tool_call_chunks('{"value": "ok"}') + [
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}},
            ],
            [{"choices": [{"delta": {"content": "done"}}]},
             {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 5}}],
        ]),
    )
    agent = simple_agent(model=model, tools=[lookup], budget=Budget(steps=6))
    result = asyncio.run(agent.run("look it up"))
    assert result.stop_reason is None
    assert result.output == "done"
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 8
