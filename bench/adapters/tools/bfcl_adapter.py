"""BFCL v3 multi-turn adapter: LOOM drives stateful backends (Lane B).

Protocol: BFCL multi-turn has no user simulator and no orchestrator; each
entry is a scripted list of user turns, function docs, initial_config and
involved_classes (stateful backend APIs). The official checker
(multi_turn_checker) re-executes the model's decoded calls turn-by-turn in
fresh backend instances and compares state + execution responses against
ground-truth execution. So the adapter:
1. instantiates the involved backend classes from initial_config for the
   LIVE run (model needs real tool results to continue);
2. wraps each documented function as a LOOM tool bound to the live backend
   instance, recording every call as a decoded string grouped by
   (user turn, model step);
3. drives one LOOM session across all user turns (messages + middleware
   state persist -- this is what +summarization/+planning are tested on,
   especially multi_turn_long_context);
4. scores with the OFFICIAL multi_turn_checker using a unique model_name
   per run (upstream caches backend instances in module globals keyed by
   model_name+entry id; reusing a name across configs/trials would leak
   state between runs).

Backend instantiation and checking import bfcl_eval lazily; offline smoke
tests never import upstream code. Function-doc schema conversion: BFCL
docs use OpenAPI-ish types ("dict", "float", nested properties); convert
to JSON-schema types LOOM/model accept, keep required as documented.
LOOM validates top-level missing/unknown/type before execution; an invalid
call becomes a ModelRetry message and is NOT recorded as a decoded call
(deviation: official handlers would execute/record the raw call; recorded
here as a deviation, count retries in the run metadata).
"""
from __future__ import annotations

import copy
import inspect
from typing import Any

from loom_session import LoomSession, ensure_loom_on_path
from scoring import format_call

_TYPE_MAP = {"dict": "object", "float": "number", "int": "integer",
             "str": "string", "bool": "boolean", "list": "array",
             "tuple": "array", "any": "string"}


def convert_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key == "type" and isinstance(value, str):
                out[key] = _TYPE_MAP.get(value, value)
            elif key in ("description", "default", "enum"):
                out[key] = value
            else:
                out[key] = convert_schema(value)
        return out
    if isinstance(node, list):
        return [convert_schema(v) for v in node]
    return node


def instantiate_backends(entry: dict, *, long_context: bool = False) -> dict:
    """Live backend instances via upstream class mapping (lazy import)."""
    import importlib
    try:  # bfcl-eval >= 2025.x layout
        from bfcl_eval.constants.executable_backend_config import (
            CLASS_FILE_PATH_MAPPING, STATELESS_CLASSES)
    except ImportError:  # bfcl-eval 3.0.0 (v3 snapshot) layout
        from bfcl.eval_checker.multi_turn_eval.multi_turn_utils import (
            CLASS_FILE_PATH_MAPPING, STATELESS_CLASSES)
    instances = {}
    for class_name in entry["involved_classes"]:
        module = importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name])
        instance = getattr(module, class_name)()
        if class_name not in STATELESS_CLASSES:
            instance._load_scenario(
                copy.deepcopy(entry.get("initial_config", {}).get(class_name, {})),
                long_context=long_context)
        instances[class_name] = instance
    return instances


def _method_for(instances: dict, func_name: str):
    for instance in instances.values():
        method = getattr(instance, func_name, None)
        if callable(method):
            return method
    raise KeyError(f"function {func_name!r} not found on involved backends")


def build_tools(entry: dict, instances: dict, recorder: list) -> list:
    ensure_loom_on_path()
    from loom.core.tools import Tool
    tools = []
    for doc in entry["function"]:
        name = doc["name"]
        method = _method_for(instances, name)
        params = convert_schema(copy.deepcopy(doc.get("parameters", {})))
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        params.setdefault("required", [])

        def make_fn(method=method, name=name):
            def fn(**kwargs):
                recorder.append(format_call(name, kwargs))
                result = method(**kwargs)
                return result if isinstance(result, str) else repr(result)
            return fn

        tools.append(Tool(name, doc.get("description", ""), make_fn(),
                          side_effect="write", schema=params))
    return tools


async def run_entry(entry: dict, config: str, *, model=None, repo_root=None,
                    system_prompt: str = "", session_sink=None) -> dict:
    """Run one BFCL entry; return decoded calls + usage. Scoring is separate."""
    if not system_prompt:
        try:
            from bfcl.constants.default_prompts import (
                DEFAULT_SYSTEM_PROMPT_WITHOUT_FUNC_DOC as system_prompt)
        except ImportError:
            system_prompt = ""
    long_context = "long_context" in entry["id"]
    instances = instantiate_backends(entry, long_context=long_context)
    recorder: list[str] = []
    tools = build_tools(entry, instances, recorder)
    session = LoomSession(config, tools, system_prompt=system_prompt,
                          model=model, repo_root=repo_root)
    if session_sink is not None:
        session_sink.append((session, recorder))
    decoded: list[list[list[str]]] = []
    for turn in entry["question"]:
        # question: list per turn of message dicts; take user content(s)
        texts = [m.get("content", "") for m in turn if m.get("role") == "user"]
        before = len(recorder)
        await session.run_user_turn("\n".join(texts))
        turn_calls = recorder[before:]
        # One step grouping per user turn: LOOM executes sequentially inside
        # the turn; official checker executes step lists in order, so a
        # single step with all calls preserves execution order/state.
        decoded.append([turn_calls] if turn_calls else [])
    return {
        "decoded": decoded,
        "tokens_in": session.tokens_in,
        "tokens_out": session.tokens_out,
        "steps": session.ledger_steps,
        "tool_calls": len(recorder),
    }


def score_entry(entry: dict, ground_truth: list, decoded: list,
                category: str, run_unique_name: str) -> dict:
    """Official checker (lazy import). run_unique_name must be unique per run."""
    try:
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
            multi_turn_checker)
    except ImportError:  # bfcl-eval 3.0.0 (v3 snapshot) layout
        from bfcl.eval_checker.multi_turn_eval.multi_turn_checker import (
            multi_turn_checker)
    return multi_turn_checker(decoded, ground_truth, entry, category,
                              run_unique_name)


def load_entries(data_dir: str, category: str) -> dict[str, dict]:
    """Load BFCL_v3_<category>.json + possible_answer from a data dir."""
    import json
    from pathlib import Path
    root = Path(data_dir)
    entries = {}
    for line in (root / f"BFCL_v3_{category}.json").read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[entry["id"]] = entry
    answers = {}
    for line in (root / "possible_answer" / f"BFCL_v3_{category}.json").read_text().splitlines():
        if line.strip():
            ans = json.loads(line)
            answers[ans["id"]] = ans["ground_truth"]
    # v3 entries carry no inline function docs; docs live in
    # multi_turn_func_doc/<backend module basename>.json per involved class.
    try:
        from bfcl_eval.constants.executable_backend_config import (
            CLASS_FILE_PATH_MAPPING)
    except ImportError:
        from bfcl.eval_checker.multi_turn_eval.multi_turn_utils import (
            CLASS_FILE_PATH_MAPPING)
    doc_cache = {}
    for entry_id, entry in entries.items():
        entry["_ground_truth"] = answers[entry_id]
        if "function" not in entry:
            docs = []
            for class_name in entry["involved_classes"]:
                base = CLASS_FILE_PATH_MAPPING[class_name].rsplit(".", 1)[-1]
                if base not in doc_cache:
                    doc_cache[base] = [
                        json.loads(line) for line in
                        (root / "multi_turn_func_doc" / f"{base}.json")
                        .read_text().splitlines() if line.strip()]
                docs.extend(doc_cache[base])
            entry["function"] = docs
    return entries
