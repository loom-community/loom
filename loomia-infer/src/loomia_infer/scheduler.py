"""Minimal continuous batching: bounded admission, per-iteration retirement, refill.

This is iteration-level scheduling, not fused tensor batching: the model adapter
contract is single-sequence, so each running request advances one decode step per
iteration and a retired request's slot is refilled from the waiting queue at the next
iteration. A batched adapter hook (one forward over many sequences) is future work.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from queue import Queue

from loomia_infer.adapter import ModelAdapter
from loomia_infer.engine import Engine, Request, Token
from loomia_infer.metrics import RequestMetrics, RequestTimer

DONE = object()


class QueueFull(RuntimeError):
    """Backpressure: the waiting queue is full."""


@dataclass
class Handle:
    """Per-request event stream: Token objects, then metrics or an exception, then DONE."""

    request_id: str
    queue: Queue = field(default_factory=Queue)


@dataclass
class _Running:
    handle: Handle
    stream: Iterator[Token]
    timer: RequestTimer


class Scheduler:
    def __init__(
        self,
        adapter: ModelAdapter,
        max_batch: int = 4,
        max_waiting: int = 16,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_batch <= 0 or max_waiting < 0:
            raise ValueError("max_batch must be > 0 and max_waiting >= 0")
        self._engine = Engine(adapter)
        self._max_batch = max_batch
        self._max_waiting = max_waiting
        self._clock = clock
        self._waiting: deque[tuple[Request, Handle]] = deque()
        self._running: list[_Running] = []
        self._metrics: list[RequestMetrics] = []

    @property
    def running_count(self) -> int:
        return len(self._running)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    def submit(self, request: Request) -> Handle:
        if len(self._waiting) >= self._max_waiting:
            raise QueueFull("waiting queue is full")
        handle = Handle(request_id=request.request_id)
        self._waiting.append((request, handle))
        return handle

    def _retire(self, entry: _Running, payload: RequestMetrics | Exception) -> None:
        self._running.remove(entry)
        if isinstance(payload, RequestMetrics):
            self._metrics.append(payload)
        entry.handle.queue.put(payload)
        entry.handle.queue.put(DONE)

    def _admit(self) -> None:
        while self._waiting and len(self._running) < self._max_batch:
            request, handle = self._waiting.popleft()
            self._running.append(_Running(
                handle=handle,
                stream=self._engine.generate(request),
                timer=RequestTimer(request.request_id, len(request.prompt), self._clock),
            ))

    def step(self) -> int:
        """Admit, advance every running request once, retire finishers, refill slots."""
        self._admit()
        for entry in list(self._running):
            try:
                token = next(entry.stream)
            except StopIteration:
                self._retire(entry, entry.timer.finish())
            except Exception as exc:
                entry.stream.close()
                self._retire(entry, exc)
            else:
                entry.timer.on_token()
                entry.handle.queue.put(token)
        self._admit()
        return len(self._running)

    def run(self) -> list[RequestMetrics]:
        """Drive every submitted request to completion (in-process, deterministic)."""
        self._metrics = []
        while self._waiting or self._running:
            self.step()
        return list(self._metrics)