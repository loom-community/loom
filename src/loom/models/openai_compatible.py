"""OpenAI-compatible Chat Completions model using the official OpenAI SDK."""
import inspect
import json
import os
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from loom.core.errors import InvalidToolArguments, VisionNotSupported
from loom.core.model import ModelEvent, ModelRequest


def _tool_arguments(tool_name: str | None, raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise InvalidToolArguments(tool_name or "", str(exc)) from exc


class OpenAICompatibleModel:
    """Chat Completions adapter backed by ``openai.AsyncOpenAI``.

    Explicit ``base_url``/``api_key``/``model`` arguments take precedence;
    omitted ones fall back to ``LOOM_MODEL_BASE_URL``,
    ``LOOM_MODEL_API_KEY`` (then ``OPENAI_API_KEY``), and ``LOOM_MODEL``,
    with defaults ``https://api.openai.com/v1`` and ``gpt-4o-mini``.
    The key is kept on the instance only; it is never journaled or logged.
    """

    def __init__(self, *, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None,
                 transport: Any | None = None, user_agent: str = "LOOM/0.0.1",
                 client: Any | None = None, stream: bool = True,
                 supports_vision: bool | None = None):
        if base_url is None:
            base_url = os.environ.get("LOOM_MODEL_BASE_URL") or "https://api.openai.com/v1"
        if api_key is None:
            api_key = os.environ.get("LOOM_MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if model is None:
            model = os.environ.get("LOOM_MODEL") or "gpt-4o-mini"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.user_agent = user_agent
        self.transport = transport
        self.client = client
        self.stream = stream
        self.supports_vision = supports_vision

    @classmethod
    def from_env(cls) -> "OpenAICompatibleModel":
        return cls()

    def _messages(self, request: ModelRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            ):
                if self.supports_vision is False:
                    raise VisionNotSupported("configured model does not support image input")
                for part in content:
                    if not isinstance(part, dict) or part.get("type") not in {"text", "image_url"}:
                        raise ValueError("unsupported multimodal content part")
                    if part.get("type") == "image_url":
                        image_url = part.get("image_url")
                        if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
                            raise ValueError("image_url content part requires a URL")
            if message.get("role") == "tool" and not message.get("tool_call_id"):
                messages.append({"role": "user", "content": "[tool result] " + str(message.get("content", ""))})
            else:
                messages.append(message)
        return messages

    async def complete(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        if not self.api_key:
            raise ValueError("api_key is required for OpenAI-compatible model: "
                             "pass api_key=... or set LOOM_MODEL_API_KEY / OPENAI_API_KEY")
        tools = [{"type": "function", "function": {key: value for key in ("name", "description", "parameters") if (value := tool.get(key)) is not None}}
                 for tool in request.tools]
        kwargs: dict[str, Any] = {"model": self.model, "messages": self._messages(request)}
        if tools:
            kwargs["tools"] = tools
        if self.transport is not None:
            response = self.transport(self.base_url + "/chat/completions", kwargs, self.api_key)
            if inspect.isawaitable(response):
                response = await response
        elif getattr(self, "stream", True):
            client = self.client or AsyncOpenAI(api_key=self.api_key, base_url=self.base_url,
                                                default_headers={"User-Agent": self.user_agent},
                                                timeout=30.0)
            try:
                calls: dict[int, dict[str, Any]] = {}
                usage_data = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0}
                stream = await client.chat.completions.create(
                    stream=True, stream_options={"include_usage": True}, **kwargs)
                async for chunk in stream:
                    data = chunk.model_dump() if hasattr(chunk, "model_dump") else chunk
                    usage = data.get("usage") or {}
                    if usage:
                        usage_data = {"input_tokens": usage.get("prompt_tokens", 0),
                                      "output_tokens": usage.get("completion_tokens", 0),
                                      "cost": usage.get("cost", 0.0)}
                    delta = ((data.get("choices") or [{}])[0].get("delta") or {})
                    if delta.get("content"):
                        yield ModelEvent(kind="text", text=delta["content"])
                    for raw in delta.get("tool_calls") or []:
                        slot = calls.setdefault(raw.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        if raw.get("id"): slot["id"] = raw["id"]
                        fn = raw.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                first = True
                for slot in calls.values():
                    yield ModelEvent(kind="tool_call", tool_name=slot["name"],
                                     tool_args=_tool_arguments(slot["name"], slot["arguments"]),
                                     call_id=slot["id"], **(usage_data if first else {}))
                    first = False
                if first and any(usage_data.values()):
                    yield ModelEvent(kind="usage", **usage_data)
                return
            finally:
                if self.client is None:
                    await client.close()
        else:
            client = self.client or AsyncOpenAI(api_key=self.api_key, base_url=self.base_url,
                                                default_headers={"User-Agent": self.user_agent})
            try:
                response = await client.chat.completions.create(**kwargs)
            finally:
                if self.client is None:
                    await client.close()
        if hasattr(response, "model_dump"):
            response = response.model_dump()
        usage = response.get("usage") or {}
        usage_data = {"input_tokens": usage.get("prompt_tokens", 0),
                      "output_tokens": usage.get("completion_tokens", 0), "cost": usage.get("cost", 0.0)}
        message = (response.get("choices") or [{}])[0].get("message") or {}
        first = True
        for raw_call in message.get("tool_calls") or []:
            call = raw_call if isinstance(raw_call, dict) else raw_call.model_dump()
            function = call.get("function") or {}
            arguments = _tool_arguments(function.get("name"), function.get("arguments", {}))
            yield ModelEvent(kind="tool_call", tool_name=function.get("name"), tool_args=arguments,
                             call_id=call.get("id"),
                             **(usage_data if first else {}))
            first = False
        text = message.get("content") or ""
        if text:
            yield ModelEvent(kind="text", text=text, **(usage_data if first else {}))
