"""Latency/throughput accounting.

TTFT = first token time - request start. TPOT = (last token - first token) / (n - 1),
0 when fewer than two tokens. Throughput = output tokens / wall seconds. Numbers are
only meaningful together with the model, hardware, dtype, and concurrency that
produced them; this module records the timings, not the environment.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestMetrics:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    ttft: float
    tpot: float
    duration: float
    throughput: float


class RequestTimer:
    """Clock-injectable timer for one request."""

    def __init__(
        self,
        request_id: str,
        prompt_tokens: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self._clock = clock
        self._start = clock()
        self._first: float | None = None
        self._last: float | None = None
        self._tokens = 0

    def on_token(self) -> None:
        now = self._clock()
        if self._first is None:
            self._first = now
        self._last = now
        self._tokens += 1

    def finish(self) -> RequestMetrics:
        duration = self._clock() - self._start
        ttft = 0.0 if self._first is None else self._first - self._start
        tpot = 0.0
        if self._tokens > 1 and self._first is not None and self._last is not None:
            tpot = (self._last - self._first) / (self._tokens - 1)
        throughput = self._tokens / duration if duration > 0 else 0.0
        return RequestMetrics(
            request_id=self.request_id,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self._tokens,
            ttft=ttft,
            tpot=tpot,
            duration=duration,
            throughput=throughput,
        )