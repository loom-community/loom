"""Tool contract and signature-derived JSON schema."""
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    function: Callable[..., Any]
    side_effect: str = "read"
    requires_approval: bool = False
    idempotent: bool = False
    timeout_s: float | None = None
    max_calls: int | None = None
    concurrency: str = "parallel"
    schema: dict[str, Any] | None = None
    wants_context: bool = False
    preserve_context: bool = False

    def __post_init__(self):
        if self.concurrency not in {"parallel", "serial", "exclusive"}:
            raise ValueError("concurrency must be parallel, serial, or exclusive")
        if self.max_calls is not None and self.max_calls < 1:
            raise ValueError("max_calls must be at least 1")

    def validate_args(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize arguments before policy or execution.

        The signature-derived schema is deliberately small, but enforcing it at
        this boundary prevents a model from changing an approved payload and
        makes invalid calls observable to the model as a retryable error.
        """
        properties = (self.schema or {}).get("properties", {})
        required = set((self.schema or {}).get("required", []))
        missing = sorted(required - kwargs.keys())
        unknown = sorted(set(kwargs) - properties.keys())
        if missing or unknown:
            raise ValueError(f"invalid arguments: missing={missing}, unknown={unknown}")
        for name, value in kwargs.items():
            expected = properties[name].get("type")
            valid = {
                "string": isinstance(value, str),
                "integer": isinstance(value, int) and not isinstance(value, bool),
                "number": isinstance(value, (int, float)) and not isinstance(value, bool),
                "boolean": isinstance(value, bool),
                "array": isinstance(value, list),
                "object": isinstance(value, dict),
            }.get(expected, True)
            if not valid:
                raise ValueError(f"invalid argument {name!r}: expected {expected}")
        return dict(kwargs)

    async def call(self, **kwargs: Any) -> Any:
        result = self.function(**kwargs)
        return await result if inspect.isawaitable(result) else result

def tool(*, side_effect: str = "read", name: str | None = None, requires_approval: bool = False, idempotent: bool = False, timeout_s: float | None = None, max_calls: int | None = None, concurrency: str = "parallel"):
    def decorate(fn: Callable[..., Any]) -> Tool:
        hints = get_type_hints(fn)
        properties: dict[str, Any] = {}
        required = []
        wants_context = "context" in inspect.signature(fn).parameters
        for param in inspect.signature(fn).parameters.values():
            if param.name == "context":
                continue
            annotation = hints.get(param.name, Any)
            properties[param.name] = {"type": _json_type(annotation)}
            if param.default is inspect.Parameter.empty:
                required.append(param.name)
        schema = {"type": "object", "properties": properties, "required": required}
        return Tool(name=name or fn.__name__, description=inspect.getdoc(fn) or "", function=fn, side_effect=side_effect, requires_approval=requires_approval, idempotent=idempotent, timeout_s=timeout_s, max_calls=max_calls, concurrency=concurrency, schema=schema, wants_context=wants_context)
    return decorate

def _json_type(annotation: Any) -> str:
    origin = getattr(annotation, "__origin__", None)
    if annotation is str: return "string"
    if annotation is int: return "integer"
    if annotation is float: return "number"
    if annotation is bool: return "boolean"
    if origin is list: return "array"
    if origin is dict: return "object"
    return "string"
