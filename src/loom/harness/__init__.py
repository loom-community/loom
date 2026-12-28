"""Official harness presets."""
from pathlib import Path
from typing import Any

from loom.core.agent import Agent
from loom.core.budget import Budget, UsageLedger
from loom.core.loop import AgentLoop, CoreJournal
from loom.core.policy import Policy, PolicyMode
from loom.core.registry import ToolRegistry
from loom.core.tools import Tool
from loom.extensions.adapters import extensions_to_tools
from loom.middleware import (
    FilesystemMiddleware,
    MiddlewareStack,
    PlanningMiddleware,
    SubagentsMiddleware,
    SummarizationMiddleware,
    UsageMiddleware,
)
from loom.models import OpenAICompatibleModel
from loom.sandbox import LocalSandbox


def _resolve_model(model, api_key, base_url):
    """Resolve preset model arguments without changing instance passthrough.

    ``model`` may be a model instance (used as-is), a model name string, or
    ``None``; the latter two build an ``OpenAICompatibleModel`` where explicit
    ``api_key``/``base_url`` win over the environment fallback.
    """
    if model is None or isinstance(model, str):
        resolved = OpenAICompatibleModel(base_url=base_url, api_key=api_key, model=model)
        if not resolved.api_key:
            raise ValueError("api_key is required: pass api_key=... or set "
                             "LOOM_MODEL_API_KEY / OPENAI_API_KEY")
        return resolved
    if api_key is not None or base_url is not None:
        raise ValueError("api_key/base_url apply only when model is a model name "
                         "or omitted; configure the model instance itself instead")
    return model


def _build(model, tools=(), budget=None, policy=PolicyMode.DEFAULT, middleware=(), *, workspace=None, subagents=(), profile="deep", extensions=(), context=None, journal=None, prepare=None):
    selected = policy if isinstance(policy, Policy) else Policy(policy)
    journal = journal or CoreJournal()
    ledger = UsageLedger(budget or Budget())
    defaults = [] if profile == "simple" else [PlanningMiddleware(journal=journal)]
    if profile == "deep":
        defaults.extend([FilesystemMiddleware(workspace) if workspace is not None else FilesystemMiddleware(), SummarizationMiddleware(journal=journal), UsageMiddleware(), SubagentsMiddleware(subagents, parent_ledger=ledger)])
    stack = MiddlewareStack([item for item in [*defaults, *middleware] if item is not None])
    selected_tools = list(tools) + extensions_to_tools(extensions)
    for item in stack.items:
        selected_tools.extend(getattr(item, "tools", ()))
    return Agent(AgentLoop(model, ToolRegistry(selected_tools), policy=selected, ledger=ledger, middleware=stack, journal=journal, context=context, prepare=prepare))

def simple_agent(*, model=None, api_key=None, base_url=None, tools=(), budget=None, policy=PolicyMode.DEFAULT, middleware=(), extensions=(), context=None, journal=None, prepare=None):
    return _build(_resolve_model(model, api_key, base_url), tools, budget, policy, middleware, profile="simple", extensions=extensions, context=context, journal=journal, prepare=prepare)

def deep_agent(*, model=None, api_key=None, base_url=None, tools=(), budget=None, policy=PolicyMode.DEFAULT, workspace=None, subagents=(), middleware=(), extensions=(), context=None, journal=None, prepare=None):
    return _build(_resolve_model(model, api_key, base_url), tools, budget, policy, middleware, workspace=workspace, subagents=subagents, extensions=extensions, context=context, journal=journal, prepare=prepare)

def research_agent(*, model=None, api_key=None, base_url=None, tools=(), sources=(), budget=None, policy=PolicyMode.DEFAULT, middleware=(), max_source_bytes=64_000, extensions=(), context=None, journal=None, prepare=None):
    source_list = list(sources)
    def list_sources() -> list[str]:
        return list(source_list)
    def read_source(source: str) -> dict[str, str]:
        if source not in source_list:
            raise ValueError(f"source not registered: {source}")
        path = Path(source)
        if path.is_file():
            if path.stat().st_size > max_source_bytes:
                return {"source": source, "content": "source exceeds configured size limit; unavailable"}
            return {"source": source, "content": path.read_text()}
        return {"source": source, "content": "registered source has no local file; content unavailable"}
    source_tools = [
        Tool("list_sources", "List registered research sources.", list_sources, schema={"type": "object", "properties": {}, "required": []}),
        Tool("read_source", "Read a registered research source.", read_source, schema={"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]}),
    ]
    return _build(_resolve_model(model, api_key, base_url), [*source_tools, *tools], budget, policy, middleware, extensions=extensions, context=context, journal=journal, prepare=prepare)

def coding_agent(*, model=None, api_key=None, base_url=None, tools=(), sandbox=None, workspace=None, budget=None, policy=PolicyMode.DEFAULT, middleware=(), extensions=(), context=None, journal=None, prepare=None):
    """Build an agent with approval-gated sandbox command and file tools."""
    if sandbox is None:
        sandbox = LocalSandbox([workspace] if workspace is not None else [])

    async def run_command(command: list[str], cwd: str | None = None) -> dict[str, Any]:
        try:
            result = await sandbox.run(command, cwd=cwd)
        except PermissionError as exc:
            return {"returncode": -1, "stdout": "", "stderr": str(exc),
                    "timed_out": False, "error": "sandbox_denied"}
        return {"returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr, "timed_out": result.timed_out}

    def write_file(path: str, content: str) -> dict[str, Any]:
        raw = Path(path)
        target = raw.resolve() if raw.is_absolute() or not sandbox.allowed_paths else (sandbox.allowed_paths[0] / raw).resolve()
        if sandbox.allowed_paths and not any(target == root or root in target.parents
                                             for root in sandbox.allowed_paths):
            raise PermissionError(f"path is sandbox-not-allowed: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return {"path": str(target), "bytes": len(content.encode())}

    command_tool = Tool("run_command", "Run a command in the local sandbox.", run_command,
                        side_effect="execute", requires_approval=True,
                        schema={"type": "object", "properties": {
                            "command": {"type": "array"}, "cwd": {"type": "string"}},
                            "required": ["command"]})
    file_tool = Tool("write_file", "Write a file in the local sandbox.", write_file,
                     side_effect="write", requires_approval=True,
                     schema={"type": "object", "properties": {
                         "path": {"type": "string"}, "content": {"type": "string"}},
                         "required": ["path", "content"]})
    return _build(_resolve_model(model, api_key, base_url), [command_tool, file_tool, *tools], budget, policy, middleware, profile="coding", extensions=extensions, context=context, journal=journal, prepare=prepare)

from .paradigms import debate_agent, plan_execute_agent, react_agent, reflexion_agent

__all__ = [
    "coding_agent",
    "debate_agent",
    "deep_agent",
    "plan_execute_agent",
    "react_agent",
    "reflexion_agent",
    "research_agent",
    "simple_agent",
]
