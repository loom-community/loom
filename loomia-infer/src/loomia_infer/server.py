"""Minimal stdlib HTTP surface: POST /v1/completions (JSON or SSE). No auth, no routing.

The handler talks only to the scheduler; it never touches model internals. A single
pump thread owns engine stepping, so requests submitted by concurrent connections are
continuously batched. Requests are not logged, so headers/credentials never reach disk.
"""

from __future__ import annotations

import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from loomia_infer.adapter import ModelAdapter
from loomia_infer.engine import Request
from loomia_infer.metrics import RequestMetrics
from loomia_infer.sampling import SamplingParams
from loomia_infer.scheduler import DONE, QueueFull, Scheduler


class InferServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, adapter: ModelAdapter, max_batch: int, max_waiting: int):
        super().__init__(address, handler)
        self.model_name = type(adapter).__name__
        self.scheduler = Scheduler(adapter, max_batch=max_batch, max_waiting=max_waiting)
        self._ids = itertools.count(1)
        self._stopped = threading.Event()
        self._pump = threading.Thread(target=self._pump_steps, daemon=True)
        self._pump.start()

    def next_id(self) -> str:
        return f"cmpl-{next(self._ids)}"

    def _pump_steps(self) -> None:
        while not self._stopped.is_set():
            if self.scheduler.step() == 0:
                self._stopped.wait(0.001)

    def server_close(self) -> None:
        self._stopped.set()
        self._pump.join(timeout=2)
        super().server_close()


class _Text:
    """Incremental UTF-8 decode so multi-byte characters stream correctly."""

    def __init__(self) -> None:
        self.pending = bytearray()

    def push(self, token_id: int) -> str:
        self.pending.append(token_id)
        try:
            text = self.pending.decode("utf-8")
        except UnicodeDecodeError:
            return ""
        self.pending.clear()
        return text

    def flush(self) -> str:
        text = self.pending.decode("utf-8", "replace")
        self.pending.clear()
        return text


def _parse(body) -> tuple[tuple[int, ...], SamplingParams, bool]:
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    raw = body.get("prompt")
    if isinstance(raw, str):
        prompt = tuple(raw.encode("utf-8"))
    elif isinstance(raw, list) and all(isinstance(t, int) for t in raw):
        prompt = tuple(raw)
    else:
        raise ValueError("prompt must be a string or a list of token ids")
    if not prompt:
        raise ValueError("prompt must be non-empty")
    stop = tuple(body.get("stop", ()))
    if not all(isinstance(t, int) for t in stop):
        raise ValueError("stop must be a list of token ids")
    params = SamplingParams(
        temperature=float(body.get("temperature", 1.0)), top_k=int(body.get("top_k", 0)),
        top_p=float(body.get("top_p", 1.0)), seed=body.get("seed"),
        max_tokens=int(body.get("max_tokens", 64)), stop=stop,
    )
    return prompt, params, bool(body.get("stream", False))


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        """Silence request logging."""

    def _send(self, status: int, payload: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _error(self, status: int, message: str) -> None:
        body = {"error": {"message": message, "type": "invalid_request_error"}}
        self._send(status, json.dumps(body).encode("utf-8"))

    def _chunk(self, request_id: str, text: str) -> None:
        chunk = {"id": request_id, "object": "text_completion", "model": self.server.model_name,
                 "choices": [{"index": 0, "text": text}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

    def do_GET(self) -> None:
        self._error(405, "only POST /v1/completions is supported")

    def do_POST(self) -> None:
        if self.path != "/v1/completions":
            return self._error(404, "unknown path")
        try:
            length = int(self.headers.get("Content-Length", 0))
            prompt, params, stream = _parse(json.loads(self.rfile.read(length) or b"{}"))
        except (ValueError, TypeError) as exc:
            return self._error(400, str(exc))
        request_id = self.server.next_id()
        try:
            handle = self.server.scheduler.submit(
                Request(prompt=prompt, params=params, request_id=request_id)
            )
        except QueueFull as exc:
            return self._error(503, str(exc))
        if stream:
            self._stream(handle, request_id)
        else:
            self._complete(handle, request_id, prompt, params)

    def _complete(self, handle, request_id: str, prompt: tuple[int, ...], params) -> None:
        tokens, metrics, failure = [], None, None
        while True:
            item = handle.queue.get()
            if item is DONE:
                break
            if isinstance(item, Exception):
                failure = item
            elif isinstance(item, RequestMetrics):
                metrics = item
            else:
                tokens.append(item.token_id)
        if failure is not None:
            return self._error(400, str(failure))
        body = {
            "id": request_id, "object": "text_completion", "model": self.server.model_name,
            "choices": [{
                "index": 0,
                "text": bytes(tokens).decode("utf-8", "replace"),
                "finish_reason": "length" if len(tokens) >= params.max_tokens else "stop",
            }],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(tokens),
                      "total_tokens": len(prompt) + len(tokens)},
            "metrics": {"ttft_seconds": metrics.ttft, "tpot_seconds": metrics.tpot,
                        "throughput_tokens_per_second": metrics.throughput},
        }
        self._send(200, json.dumps(body).encode("utf-8"))

    def _stream(self, handle, request_id: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        text = _Text()
        while True:
            item = handle.queue.get()
            if item is DONE:
                break
            if isinstance(item, Exception):
                self.wfile.write(f"data: {json.dumps({'error': str(item)})}\n\n".encode())
                break
            if isinstance(item, RequestMetrics):
                continue
            piece = text.push(item.token_id)
            if piece:
                self._chunk(request_id, piece)
        tail = text.flush()
        if tail:
            self._chunk(request_id, tail)
        self.wfile.write(b"data: [DONE]\n\n")


def make_server(adapter: ModelAdapter, host: str = "127.0.0.1", port: int = 0,
                max_batch: int = 4, max_waiting: int = 16) -> InferServer:
    if adapter.vocab_size > 256:
        raise ValueError("this endpoint assumes a byte-level vocabulary (<= 256)")
    return InferServer((host, port), _Handler, adapter, max_batch, max_waiting)


def serve(adapter: ModelAdapter, host: str = "127.0.0.1", port: int = 8000, **kwargs) -> None:
    server = make_server(adapter, host, port, **kwargs)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()