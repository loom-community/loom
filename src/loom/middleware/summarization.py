"""Deterministic history compaction and reversible offloading."""
from __future__ import annotations

import hashlib
from typing import Any


class OffloadedHistory:
    def __init__(self): self._store: dict[str, list[dict[str, Any]]] = {}
    def put(self, messages):
        key = f"history-{len(self._store)+1}"; self._store[key] = list(messages); return key
    def get(self, key): return list(self._store[key])


class SummarizationMiddleware:
    name = "summarization"
    def __init__(self, max_messages=20, store=None, *, max_chars: int | None = None,
                 max_tokens: int | None = None, tail_messages: int = 6, summarizer=None,
                 journal=None):
        self.max_messages = max_messages; self.store = store or OffloadedHistory()
        self.max_chars, self.max_tokens, self.tail_messages = max_chars, max_tokens, tail_messages
        self.summarizer, self.journal = summarizer, journal
        from loom.core.tools import Tool
        def read_offloaded_history(key: str):
            try:
                return self.store.get(key)
            except KeyError:
                return {"error": "unknown_offloaded_history_key", "key": key,
                        "available_keys": list(self.store._store)}
        self.tools = [Tool("read_offloaded_history",
                           "Read history messages offloaded by summarization, by key.",
                           read_offloaded_history, side_effect="read",
                           schema={"type": "object", "properties": {"key": {"type": "string"}},
                                   "required": ["key"]}, preserve_context=True)]

    def _estimate(self, messages): return sum(len(str(m.get("content", ""))) for m in messages)

    async def on_model_call(self, context, request, call):
        limit = self.max_chars
        if limit is None and self.max_tokens is not None: limit = self.max_tokens * 4
        if limit is None: limit = self.max_messages * 200
        if len(request.messages) <= self.max_messages and self._estimate(request.messages) <= limit:
            return await call(request)
        messages = request.messages
        protected = [m for m in messages if (
            m.get("role") == "system"
            or str(m.get("content", "")).startswith("[loom:")
            or (m.get("compression_protected", False) and m.get("role") != "tool")
        )]
        first_user = next((m for m in messages if m.get("role") == "user"), None)
        if first_user is not None and all(first_user is not item for item in protected):
            protected.append(first_user)

        tail_start = len(messages) - self.tail_messages if self.tail_messages else len(messages)
        tail_start = max(0, tail_start)
        while tail_start < len(messages) and messages[tail_start].get("role") == "tool":
            call_id = messages[tail_start].get("tool_call_id")
            call_index = next((index for index in range(tail_start - 1, -1, -1)
                               if messages[index].get("role") == "assistant"
                               and any(call.get("id") == call_id
                                       for call in messages[index].get("tool_calls", []))), None)
            if call_index is None:
                tail_start += 1
            else:
                tail_start = call_index
                break
        for message in messages:
            if message.get("role") != "tool" or not message.get("compression_protected", False):
                continue
            call_id = message.get("tool_call_id")
            call_index = next((index for index, candidate in enumerate(messages)
                               if candidate.get("role") == "assistant"
                               and any(call.get("id") == call_id
                                       for call in candidate.get("tool_calls", []))), None)
            if call_index is not None:
                tail_start = min(tail_start, call_index)
        protected_ids = {id(message) for message in protected}
        tail = [message for message in messages[tail_start:] if id(message) not in protected_ids]
        retained = protected_ids | {id(message) for message in tail}
        middle = [message for message in messages if id(message) not in retained]
        if not middle: return await call(request)
        try:
            if self.summarizer:
                summary = self.summarizer(middle)
                if hasattr(summary, "__await__"): summary = await summary
            else:
                digest = hashlib.sha256(repr(middle).encode()).hexdigest()[:12]
                summary = f"[loom:summary deterministic-offline] {len(middle)} messages sha256:{digest}"
            key = self.store.put(middle)
            request.messages[:] = protected + [{"role": "system", "content": summary + f" [offloaded_history key={key}; use read_offloaded_history to retrieve]", "offloaded_history": key}] + tail
            values = getattr(context, "values", context.metadata)
            values.setdefault("offloaded_history", []).append(key)
            if self.journal: self.journal.append("history_compacted", removed=len(middle), kept=len(request.messages), summary_hash=hashlib.sha256(str(summary).encode()).hexdigest())
        except Exception as exc:
            if self.journal: self.journal.append("summarization_failed", error=str(exc))
        return await call(request)
