"""Small, dependency-free MCP JSON-RPC client and server.

The client deliberately keeps the original newline-delimited stdio API while
also supporting MCP HTTP endpoints (including streamable SSE responses).
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import sys
import typing
from dataclasses import dataclass, field
from typing import Any
from urllib.request import Request, urlopen

from loom.core.policy import Policy
from loom.core.types import Action

from .registry import Extension, ExtensionRegistry, TrustLevel

ERR_TIMEOUT = "timeout"
ERR_CONNECT = "connect_error"
ERR_PROTOCOL = "protocol_error"
ERR_TOOL_NOT_FOUND = "tool_not_found"
ERR_DESCRIPTION_CHANGED = "description_hash_changed"
ERR_MCP = "mcp_error"


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def _truncate(value: Any, limit: int | None) -> Any:
    if limit is None or limit <= 0 or _json_size(value) <= limit:
        return value
    # MCP results commonly contain text content. Keep the envelope and make
    # truncation explicit so callers never mistake incomplete output for data.
    result = dict(value) if isinstance(value, dict) else {"result": value}
    content = result.get("content")
    if isinstance(content, list):
        remaining = limit
        clipped = []
        for item in content:
            item = dict(item) if isinstance(item, dict) else {"text": str(item)}
            if "text" in item:
                text = str(item["text"])
                # Reserve room for the explicit marker and envelope. UTF-8
                # slicing is done by characters and then bounded by bytes.
                text = text[: max(0, remaining)]
                while _json_size({"content": clipped + [{"type": item.get("type", "text"), "text": text}]}) > limit and text:
                    text = text[:-1]
                item["text"] = text
            clipped.append(item)
            if _json_size({"content": clipped}) >= limit:
                break
        result["content"] = clipped
    result["truncated"] = True
    result["original_bytes"] = _json_size(value)
    result["max_result_bytes"] = limit
    # Account for the explicit metadata as well as the payload.  If the
    # budget is very small, trim text further until the serialized envelope
    # itself fits (metadata is retained as the safety signal).
    while _json_size(result) > limit and isinstance(result.get("content"), list):
        text_items = [item for item in result["content"] if isinstance(item, dict) and "text" in item]
        if not text_items or not text_items[-1]["text"]:
            break
        text_items[-1]["text"] = text_items[-1]["text"][:-1]
    return result


def _sse_json(payload: bytes) -> dict[str, Any]:
    """Decode a JSON response or a streamable SSE response."""
    text = payload.decode("utf-8", errors="replace")
    if "text/event-stream" not in text and text.lstrip().startswith("{"):
        return json.loads(text)
    data: list[str] = []
    for line in text.splitlines():
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
    if not data:
        raise MCPError("SSE response contained no data")
    return json.loads("\n".join(data))


@dataclass
class MCPClient:
    command: list[str] | str | None = None
    timeout: float = 30.0
    registry: ExtensionRegistry | None = None
    url: str | None = None
    endpoint: str | None = None
    reconnects: int = 1
    cache_ttl: float = 30.0
    max_result_bytes: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    _proc: Any = None
    _next_id: int = 0
    _tools_cache: tuple[float, list[dict[str, Any]]] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.command, str) and self.command.startswith(("http://", "https://")):
            self.url, self.command = self.command, None
        self.url = self.url or self.endpoint

    @property
    def is_http(self) -> bool:
        return bool(self.url)

    async def connect(self):
        if self.is_http:
            await self._request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                                "clientInfo": {"name": "loom", "version": "0.0.1"}})
            await self._request("notifications/initialized", {})
            return self
        if not self.command:
            raise MCPError("no MCP command or URL configured")
        self._proc = await self._spawn()
        await self._request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                             "clientInfo": {"name": "loom", "version": "0.0.1"}})
        await self._request("notifications/initialized", {})
        return self

    async def _spawn(self):
        if not self.command:
            raise MCPError("no MCP command or URL configured")
        try:
            return await asyncio.create_subprocess_exec(*self.command, stdin=asyncio.subprocess.PIPE,
                                                        stdout=asyncio.subprocess.PIPE)
        except OSError as exc:
            raise MCPError(f"failed to start MCP server {self.command!r}: {exc}") from exc

    async def _http_request(self, payload: bytes) -> dict[str, Any]:
        def send() -> dict[str, Any]:
            headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers}
            with urlopen(Request(self.url, data=payload, headers=headers, method="POST"), timeout=self.timeout) as response:
                body = response.read()
                return _sse_json(body) if body.strip() else {}
        return await asyncio.to_thread(send)

    async def _request(self, method: str, params: dict[str, Any], *, _reconnect: bool = True) -> dict[str, Any]:
        self._next_id += 1
        ident = self._next_id
        payload = json.dumps({"jsonrpc": "2.0", "id": ident, "method": method, "params": params}).encode()
        attempts = self.reconnects + 1 if _reconnect else 1
        for attempt in range(attempts):
            try:
                if self.is_http:
                    msg = await asyncio.wait_for(self._http_request(payload), self.timeout)
                else:
                    if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                        raise ConnectionError("MCP stdio is not connected")
                    self._proc.stdin.write(payload + b"\n")
                    await self._proc.stdin.drain()
                    while True:
                        line = await asyncio.wait_for(self._proc.stdout.readline(), self.timeout)
                        if not line:
                            try:
                                await asyncio.wait_for(self._proc.wait(), 1.0)
                            except TimeoutError:
                                pass
                            raise ConnectionError(
                                f"MCP server {self.command!r} closed stdout "
                                f"(exit code {self._proc.returncode}); check the command and script path")
                        msg = json.loads(line)
                        if msg.get("id") != ident:
                            continue
                        break
                if "error" in msg:
                    raise MCPError(msg["error"])
                return msg.get("result", {})
            except TimeoutError:
                if attempt + 1 == attempts:
                    raise TimeoutError("MCP request timed out") from None
            except (ConnectionError, OSError, json.JSONDecodeError) as exc:
                if attempt + 1 == attempts:
                    raise MCPError(str(exc)) from exc
                if not self.is_http and self.command:
                    self._proc = await self._spawn()
                    await self._request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                                        "clientInfo": {"name": "loom", "version": "0.0.1"}},
                                        _reconnect=False)
                    await self._request("notifications/initialized", {}, _reconnect=False)

        raise MCPError("MCP request failed")

    async def discover(self, *, refresh: bool = False) -> list[Extension]:
        now = asyncio.get_running_loop().time()
        if not refresh and self._tools_cache and now - self._tools_cache[0] < self.cache_ttl:
            raw = self._tools_cache[1]
        else:
            result = await self._request("tools/list", {})
            raw = list(result.get("tools", []))
            self._tools_cache = (now, raw)
        items = []
        for item in raw:
            desc = item.get("description", "")
            ext = Extension(item["name"], "tool", _MCPTool(self, item["name"]), desc,
                            TrustLevel.EXTERNAL, description_hash=hashlib.sha256(desc.encode()).hexdigest(),
                            source="mcp", schema=item.get("inputSchema"))
            if self.registry:
                self.registry.register(ext)
            items.append(ext)
        return items

    async def call(self, name: str, arguments: dict[str, Any], *, pinned_hash: str | None = None):
        await self.discover(refresh=bool(pinned_hash))
        item = next((x for x in (self._tools_cache or (0, []))[1] if x.get("name") == name), None)
        if item is None:
            return {"error": {"code": ERR_TOOL_NOT_FOUND, "name": name}, "untrusted": True}
        actual = hashlib.sha256(item.get("description", "").encode()).hexdigest()
        if pinned_hash and actual != pinned_hash:
            return {"error": {"code": ERR_DESCRIPTION_CHANGED, "name": name, "expected": pinned_hash,
                               "actual": actual, "requires_approval": True}, "untrusted": True}
        try:
            result = await self._request("tools/call", {"name": name, "arguments": arguments})
            result = _truncate(result, self.max_result_bytes)
            if isinstance(result, dict):
                result.setdefault("untrusted", True)
            return result
        except TimeoutError:
            return {"error": {"code": ERR_TIMEOUT, "name": name}, "untrusted": True}
        except MCPError as exc:
            return {"error": {"code": ERR_MCP, "name": name, "message": str(exc)}, "untrusted": True}
        except Exception as exc:
            return {"error": {"code": ERR_PROTOCOL, "name": name, "message": str(exc)}, "untrusted": True}

    async def close(self):
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            await self._proc.wait()


class _MCPTool:
    def __init__(self, client, name):
        self.client, self.name = client, name

    async def call(self, **kwargs):
        return await self.client.call(self.name, kwargs)


class MCPError(RuntimeError):
    pass


class MCPServer:
    """Expose named callables as MCP tools over newline-delimited stdio JSON-RPC."""
    def __init__(self, tools: dict[str, Any] | None = None, *, workflow=None, agent=None,
                 policy: Policy | None = None):
        self.tools = dict(tools or {})
        if workflow is not None: self.tools.setdefault("loom_workflow", workflow)
        if agent is not None: self.tools.setdefault("loom_agent", agent)
        self.policy = policy or Policy()

    @staticmethod
    def _schema(fn: Any) -> dict[str, Any]:
        hints = typing.get_type_hints(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for parameter in inspect.signature(fn).parameters.values():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            annotation = hints.get(parameter.name, parameter.annotation)
            kind = {str: "string", int: "integer", float: "number", bool: "boolean"}.get(annotation, "string")
            properties[parameter.name] = {"type": kind}
            if parameter.default is inspect.Parameter.empty:
                required.append(parameter.name)
        return {"type": "object", "properties": properties, "required": required}

    @staticmethod
    def _validate(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
        properties = schema["properties"]
        missing = [name for name in schema["required"] if name not in arguments]
        unknown = [name for name in arguments if name not in properties]
        if missing or unknown:
            raise ValueError(f"invalid arguments: missing={missing}, unknown={unknown}")

    async def serve(self, reader=None, writer=None):
        reader = reader or asyncio.StreamReader()
        if writer is None:
            loop = asyncio.get_running_loop()
            reader = asyncio.StreamReader()
            await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
            transport, protocol = await loop.connect_write_pipe(asyncio.Protocol, sys.stdout.buffer)
            writer = asyncio.StreamWriter(transport, protocol, reader, loop)
        while line := await reader.readline():
            try:
                msg = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                await self._write(writer, None, error={"code": -32700, "message": "Parse error"})
                continue
            ident = msg.get("id") if isinstance(msg, dict) else None
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
                await self._write(writer, None, error={"code": -32600, "message": "Invalid Request"})
                continue
            method = msg["method"]
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "loom", "version": "0.0.1"}}
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                result = {"tools": [{"name": n, "description": getattr(f, "__doc__", "") or "", "inputSchema": self._schema(f)} for n, f in self.tools.items()]}
            elif method == "tools/call":
                params = msg.get("params")
                try:
                    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                        raise ValueError("missing tool name")
                    name = params["name"]
                    fn = self.tools[name]
                    arguments = params.get("arguments", {})
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must be an object")
                    schema = self._schema(fn)
                    self._validate(schema, arguments)
                    bound = inspect.signature(fn).bind(**arguments)
                    bound.apply_defaults()
                    effective_arguments = dict(bound.arguments)
                    effect = effective_arguments.get("side_effect", "read")
                    action_args = {**effective_arguments, "side_effect": effect}
                    decision = self.policy.check(Action(kind="tool", name=name, args=action_args))
                    if decision != "allow":
                        raise PermissionError("approval required for tool call")
                    value = fn(**arguments)
                    value = await value if inspect.isawaitable(value) else value
                    result = {"isError": False, "content": [{"type": "text", "text": json.dumps(value, default=str)}]}
                except KeyError:
                    await self._write(writer, ident, error={"code": -32602, "message": "unknown tool"})
                    continue
                except ValueError as exc:
                    await self._write(writer, ident, error={"code": -32602, "message": str(exc)})
                    continue
                except PermissionError as exc:
                    result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
                except Exception as exc:
                    result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            else:
                await self._write(writer, ident, error={"code": -32601, "message": "Method not found"})
                continue
            if ident is not None:
                await self._write(writer, ident, result=result)

    async def _write(self, writer, ident, *, result=None, error=None):
        payload = {"jsonrpc": "2.0", "id": ident}
        payload["error" if error is not None else "result"] = error if error is not None else result
        writer.write((json.dumps(payload) + "\n").encode())
        await writer.drain()
