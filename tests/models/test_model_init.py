"""Contract tests for parameter-based model initialization with env fallback."""
import asyncio
import dataclasses
import json

import pytest

from loom.core.model import ModelRequest
from loom.models import OpenAICompatibleModel


@pytest.fixture(autouse=True)
def _clean_model_env(monkeypatch):
    for name in ("LOOM_MODEL_API_KEY", "OPENAI_API_KEY", "LOOM_MODEL_BASE_URL", "LOOM_MODEL"):
        monkeypatch.delenv(name, raising=False)


async def _collect(iterator):
    return [event async for event in iterator]


def _text_request():
    return ModelRequest([{"role": "user", "content": "hi"}], [])


def test_explicit_parameters_drive_request_configuration():
    captured = {}

    def transport(url, payload, key):
        captured.update(url=url, payload=payload, key=key)
        return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    model = OpenAICompatibleModel(base_url="https://param.test/v1/", api_key="param-secret",
                                  model="param-model", transport=transport)
    events = asyncio.run(_collect(model.complete(_text_request())))
    assert [event.text for event in events if event.kind == "text"] == ["ok"]
    assert captured["url"] == "https://param.test/v1/chat/completions"
    assert captured["key"] == "param-secret"
    assert captured["payload"]["model"] == "param-model"


def test_omitted_parameters_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    model = OpenAICompatibleModel()
    assert model.api_key == "env-secret"
    assert model.base_url == "https://env.test/v1"
    assert model.model == "env-model"


def test_openai_api_key_is_the_fallback_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    assert OpenAICompatibleModel().api_key == "openai-secret"
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "loom-secret")
    assert OpenAICompatibleModel().api_key == "loom-secret"


def test_explicit_parameters_take_precedence_over_environment(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    model = OpenAICompatibleModel(base_url="https://param.test/v1", api_key="param-secret",
                                  model="param-model")
    assert model.api_key == "param-secret"
    assert model.base_url == "https://param.test/v1"
    assert model.model == "param-model"


def test_partial_parameters_mix_with_environment(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    model = OpenAICompatibleModel(api_key="param-secret")
    assert model.api_key == "param-secret"
    assert model.base_url == "https://env.test/v1"
    assert model.model == "env-model"


def test_defaults_without_environment_or_parameters():
    model = OpenAICompatibleModel()
    assert model.base_url == "https://api.openai.com/v1"
    assert model.model == "gpt-4o-mini"
    assert model.api_key is None


def test_from_env_matches_parameterless_construction(monkeypatch):
    monkeypatch.setenv("LOOM_MODEL_API_KEY", "env-secret")
    monkeypatch.setenv("LOOM_MODEL_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("LOOM_MODEL", "env-model")
    from_env = OpenAICompatibleModel.from_env()
    direct = OpenAICompatibleModel()
    assert (from_env.api_key, from_env.base_url, from_env.model) == (
        direct.api_key, direct.base_url, direct.model)


def test_missing_key_raises_clear_error_at_request_time():
    model = OpenAICompatibleModel(base_url="https://param.test/v1", model="param-model")
    with pytest.raises(ValueError, match="LOOM_MODEL_API_KEY") as caught:
        asyncio.run(_collect(model.complete(_text_request())))
    assert "OPENAI_API_KEY" in str(caught.value)
    assert "api_key" in str(caught.value)


def test_api_key_never_reaches_the_journal(monkeypatch):
    from loom import Budget
    from loom.harness import simple_agent

    class Completions:
        async def create(self, **kwargs):
            async def chunks():
                yield {"choices": [{"delta": {"content": "ok"}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
            return chunks()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    secret = "journal-must-not-leak-this"
    model = OpenAICompatibleModel(base_url="https://param.test/v1", api_key=secret,
                                  model="param-model", client=Client())
    agent = simple_agent(model=model, budget=Budget(steps=3))
    result = asyncio.run(agent.run("hi"))
    assert result.output == "ok"
    assert secret not in json.dumps(agent.loop.journal.snapshot(), default=str)
    assert secret not in json.dumps(dataclasses.asdict(result), default=str)
