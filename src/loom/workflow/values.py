"""Value references used by Workflow IR."""
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StateRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: str = Field(alias="$state")

class ConstRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    const: Any = Field(alias="$const")

class TemplateRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template: str = Field(alias="$template")

class NodeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node: str = Field(alias="$node")
    path: str = ""

class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact: str = Field(alias="$artifact")
    media_type: str | None = None
    bytes: int | None = None
    sha256: str | None = None

ValueRef = StateRef | ConstRef | TemplateRef | NodeRef | ArtifactRef


def value_ref(value: Any) -> ValueRef:
    if isinstance(value, (StateRef, ConstRef, TemplateRef, NodeRef, ArtifactRef)):
        return value
    if isinstance(value, dict):
        for key, cls in (("$state", StateRef), ("$const", ConstRef), ("$template", TemplateRef), ("$node", NodeRef), ("$artifact", ArtifactRef)):
            if key in value:
                return cls.model_validate(value)
    return ConstRef.model_validate({"$const": value})


def resolve_ref(ref: Any, *, state: dict[str, Any], inputs: dict[str, Any] | None = None,
                outputs: dict[str, Any] | None = None) -> Any:
    """Resolve a ValueRef without exposing a mutable global state object."""
    raw = ref.model_dump(by_alias=True) if hasattr(ref, "model_dump") else ref
    if not isinstance(raw, dict):
        return raw
    if "$const" in raw: return raw["$const"]
    if "$state" in raw: return state.get(raw["$state"])
    if "$template" in raw:
        import re
        context = {**(inputs or {}), **state}
        def _lookup(m):
            # Escape branch: \{{ -> {{, \}} -> }}, \\ -> \ (emitted verbatim,
            # never re-interpolated). Only these three are escapes; any other
            # backslash stays literal. No escape convention was promised by
            # design §6.3; this is the minimal non-conflicting addition.
            if m.group(1) is not None:
                return m.group(1)
            # {{path}} / {{path | json}} over the documented state. / inputs.
            # namespaces (design §6.3); strip one namespace prefix, look up in
            # the merged context, missing -> "". No filter -> str(); `| json` ->
            # json.dumps(value, ensure_ascii=False, sort_keys=True). Any other
            # filter name raises ValueError (explicit, not silently swallowed).
            path, sep, filt = m.group(2).partition("|")
            path = path.strip()
            for prefix in ("state.", "inputs."):
                if path.startswith(prefix):
                    path = path[len(prefix):]
                    break
            value = context.get(path, "")
            if not sep:
                return str(value)
            filt = filt.strip()
            if filt == "json":
                return json.dumps(value, ensure_ascii=False, sort_keys=True)
            raise ValueError(f"unknown template filter: {filt!r}")
        return re.sub(r"\\(\{\{|\}\}|\\)|\{\{\s*([^}]+?)\s*\}\}", _lookup, raw["$template"])
    if "$node" in raw:
        value = (outputs or {}).get(raw["$node"])
        for part in raw.get("path", "").split(".") if raw.get("path") else []:
            value = value.get(part) if isinstance(value, dict) else None
        return value
    # Artifacts are opaque references at workflow level; consumers resolve them.
    if "$artifact" in raw: return raw
    return raw
