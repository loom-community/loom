"""Contract tests for parameter-based agent initialization in harness presets."""
import asyncio
import json

import pytest

from loom import Budget, ScriptedModel, tool
from loom.harness import coding_agent, deep_agent, research_agent, simple_agent
from loom.models import OpenAICompatibleModel
from loom.models import openai_compatible as adapter


@pytest.fixture(autouse=True)
def _clean_model_env(monkeypatch):
    for name in ("LOOM_MODEL_API_KEY", "OPENAI_API_KEY", "LOOM_MODEL_BASE_URL", "LOOM_MODEL"):
        monkeypatch.delenv(name, raising=False)


def _fake_async_openai(instances, responses=None):
    """AsyncOpenAI stand-in recording constructor kwargs and streaming replies."""
    class Completions:
        def __init__(self, owner):
            self.owner = owner

        async def create(self, **kwargs):
            self.owner.payloads.append(kwargs)
            chunks_for_call = (responses.pop(0) if responses is not None
                               else [{"choices": [{"delta": {"content": "ok"}}],
                                      "usage": {"prompt_tokens": 2, "completion_tokens": 1}}])

            async def stream():
                for chunk in chunks_for_call:
                    yield chunk
            return stream()

    class Client:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.payloads = []
            self.closed = 0
            self.chat = type("Chat", (), {})()
            self.chat.completions = Completions(self)
            instances.append(self)

        async def close(self):
            self.closed += 1

    return Client


def test_preset_parameters_initialize_request_configuration(monkeypatch):
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _fake_async_openai(instances))
    agent = simple_agent(model="param-model", api_key="param-secret",
                         base_url="https://param.test/v1", budget=Budget(steps=3))
    result = asyncio.run(agent.run("hi"))
    assert result.output == "ok"
    assert result.usage.input_tokens == 2 and result.usage.output_tokens == 1
    assert len(instances) == 1
    assert instances[0].init_kwargs["api_key"] == "param-secret"
    assert instances[0].init_kwargs["base_url"] == "https://param.test/v1"
    assert instances[0].payloads[0]["model"] == "param-model"
    assert instances[0].payloads[0]["stream"] is True
    assert instances[0].payloads[0]["stream_options"] == {"include_usage": True}
    assert instances[0].closed == 1


def test_preset_without_arguments_uses_environment(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _fake_async_openai(instances))
    agent = simple_agent(budget=Budget(steps=3))
    assert asyncio.run(agent.run("hi")).output == "ok"
    assert instances[0].init_kwargs["api_key"] == "env-secret"
    assert instances[0].init_kwargs["base_url"] == "https://env.test/v1"
    assert instances[0].payloads[0]["model"] == "env-model"


def test_preset_explicit_parameters_beat_environment(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _fake_async_openai(instances))
    agent = simple_agent(model="param-model", api_key="param-secret",
                         base_url="https://param.test/v1", budget=Budget(steps=3))
    asyncio.run(agent.run("hi"))
    assert instances[0].init_kwargs["api_key"] == "param-secret"
    assert instances[0].init_kwargs["base_url"] == "https://param.test/v1"
    assert instances[0].payloads[0]["model"] == "param-model"


def test_preset_partial_parameters_fall_back_per_field(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI", _fake_async_openai(instances))
    agent = simple_agent(api_key="param-secret", budget=Budget(steps=3))
    asyncio.run(agent.run("hi"))
    assert instances[0].init_kwargs["api_key"] == "param-secret"
    assert instances[0].init_kwargs["base_url"] == "https://env.test/v1"
    assert instances[0].payloads[0]["model"] == "env-model"


def test_preset_tool_calls_work_with_parameter_initialization(monkeypatch):
    seen = []

    @tool(side_effect="read")
    async def lookup(value: str) -> str:
        """Look up a value."""
        seen.append(value)
        return value

    tool_call_chunks = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1",
             "function": {"name": "lookup", "arguments": '{"value": "ok"}'}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    ]
    text_chunks = [
        {"choices": [{"delta": {"content": "done"}}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]
    instances = []
    monkeypatch.setattr(adapter, "AsyncOpenAI",
                        _fake_async_openai(instances, [tool_call_chunks, text_chunks]))
    agent = simple_agent(model="param-model", api_key="param-secret",
                         base_url="https://param.test/v1", tools=[lookup],
                         budget=Budget(steps=6))
    result = asyncio.run(agent.run("look it up"))
    assert result.stop_reason is None
    assert result.output == "done"
    assert seen == ["ok"]
    assert result.usage.input_tokens == 12 and result.usage.output_tokens == 5
    assert "param-secret" not in json.dumps(agent.loop.journal.snapshot(), default=str)


def test_preset_model_instance_passthrough_is_unchanged():
    scripted = ScriptedModel([{"kind": "text", "text": "scripted"}])
    agent = simple_agent(model=scripted, budget=Budget(steps=3))
    assert agent.loop.model is scripted
    assert asyncio.run(agent.run("hi")).output == "scripted"


def test_preset_rejects_credentials_alongside_model_instance():
    scripted = ScriptedModel([{"kind": "text", "text": "scripted"}])
    with pytest.raises(ValueError, match="model instance"):
        simple_agent(model=scripted, api_key="param-secret")
    with pytest.raises(ValueError, match="model instance"):
        simple_agent(model=scripted, base_url="https://param.test/v1")


@pytest.mark.parametrize("preset", [simple_agent, deep_agent, research_agent, coding_agent])
def test_every_preset_requires_a_clear_key_configuration(preset):
    with pytest.raises(ValueError, match="LOOM_MODEL_API_KEY") as caught:
        preset(model="param-model")
    assert "OPENAI_API_KEY" in str(caught.value)


@pytest.mark.parametrize("preset", [simple_agent, deep_agent, research_agent, coding_agent])
def test_every_preset_accepts_parameter_initialization(preset):
    agent = preset(model="param-model", api_key="param-secret",
                   base_url="https://param.test/v1")
    resolved = agent.loop.model
    assert isinstance(resolved, OpenAICompatibleModel)
    assert resolved.api_key == "param-secret"
    assert resolved.base_url == "https://param.test/v1"
    assert resolved.model == "param-model"
