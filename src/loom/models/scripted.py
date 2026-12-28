"""Deterministic model for examples and semantic tests."""
from collections.abc import AsyncIterator, Iterable

from loom.core.model import ModelEvent, ModelRequest


class ScriptedModel:
    def __init__(self, responses: Iterable[ModelEvent | str]):
        self._responses = list(responses)
        self.calls: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        """Consume exactly one scripted response per model turn.

        Exhaustion is explicit rather than silently replaying the script: the
        loop turns the ``exhausted`` event into a structured terminal result.
        """
        self.calls.append(ModelRequest(
            [dict(message) for message in request.messages],
            list(request.tools),
            dict(request.metadata),
        ))
        if not self._responses:
            yield ModelEvent(kind="exhausted", text="scripted model exhausted")
            return
        response = self._responses.pop(0)
        if isinstance(response, ModelEvent):
            yield response
        elif isinstance(response, str):
            yield ModelEvent(kind="text", text=response)
        elif "tool_call" in response:
            call = response["tool_call"]
            yield ModelEvent(kind="tool_call", tool_name=call["name"], tool_args=call.get("arguments", {}))
        else:
            yield ModelEvent(kind="text", text=response.get("text", ""))
