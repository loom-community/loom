"""Offline smoke for the SWE-bench adapter: ScriptedModel, zero model cost.

Proves, on a synthetic 1-file repo, for each of the three configs:
  1. the agent assembles and its tool set is exactly as designed
     (coding_minus_planning's shell tools match coding_agent's);
  2. approval-gated calls pause and auto-approve resume drives to terminal;
  3. extract_patch yields a unified diff that `git apply --check`s cleanly
     on a pristine copy and actually fixes the bug;
  4. predictions.jsonl passes validate_predictions;
  5. coding_plus_filesystem writes memory outside the repo and the patch
     contains no .loom/ paths.
Mutation checks: validate_predictions must FAIL on each corrupted variant
(missing key, extra/gold key, duplicate id, unknown id, null patch,
non-diff patch, truncated hunk, missing instance).

Run from repo root:  PYTHONPATH=src:bench/adapters/swe python bench/adapters/swe/smoke.py
Writes bench/ablation-v3/pilot/swe-smoke.json. Exit 0 iff all checks pass.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from adapter import (  # noqa: E402
    CONFIGS, build_agent, build_prompt, extract_patch,
    run_with_auto_approve, validate_predictions, write_predictions,
)
from loom import ScriptedModel  # noqa: E402

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
ISSUE = "add() subtracts instead of adding: add(2, 3) returns -1, expected 5."


def tool(name, **arguments):
    return {"tool_call": {"name": name, "arguments": arguments}}


SCRIPTS = {
    "coding_minus_planning": [
        tool("run_command", command=["cat", "calc.py"]),
        tool("write_file", path="calc.py", content=FIXED),
        {"text": "Fixed add() to use +."},
    ],
    "coding": [
        tool("write_plan", steps=[
            {"id": "1", "title": "inspect calc.py", "status": "in_progress"},
            {"id": "2", "title": "fix and verify", "status": "pending"},
        ]),
        tool("run_command", command=["cat", "calc.py"]),
        tool("write_file", path="calc.py", content=FIXED),
        tool("update_step", step_id="2", status="completed", detail="patched"),
        {"text": "Fixed add() to use +."},
    ],
    "coding_plus_filesystem": [
        tool("write_plan", steps=[
            {"id": "1", "title": "inspect, note, fix", "status": "in_progress"},
        ]),
        tool("write_memory", content="calc.py add() uses - instead of +."),
        tool("run_command", command=["cat", "calc.py"]),
        tool("write_file", path="calc.py", content=FIXED),
        tool("read_memory"),
        {"text": "Fixed add() to use +."},
    ],
}
# read_artifact is auto-added by AgentLoop to every config (equal footing).
EXPECTED_TOOLS = {
    "coding": {"run_command", "write_file", "write_plan", "update_step",
               "read_artifact"},
    "coding_minus_planning": {"run_command", "write_file", "read_artifact"},
    "coding_plus_filesystem": {"run_command", "write_file", "write_plan",
                               "update_step", "read_memory", "write_memory",
                               "read_artifact"},
}


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir(parents=True)
    (repo / "calc.py").write_text(BUGGY)
    for args in (["init", "-q"], ["config", "user.email", "smoke@example.invalid"],
                 ["config", "user.name", "smoke"], ["add", "-A"],
                 ["commit", "-qm", "base"]):
        subprocess.check_call(["git", "-C", str(repo), *args])
    return repo


def tool_fingerprint(agent) -> dict:
    return {
        name: (t.description, json.dumps(t.schema, sort_keys=True),
               t.side_effect, t.requires_approval)
        for name, t in agent.loop.registry._tools.items()
    }


async def run_config(config: str, root: Path) -> dict:
    repo = make_repo(root / config)
    scratch = root / config / "scratch"
    agent = build_agent(config, ScriptedModel(SCRIPTS[config]), repo, scratch)
    tools = set(agent.loop.registry._tools)
    assert tools == EXPECTED_TOOLS[config], (config, tools)
    result, approvals = await run_with_auto_approve(agent, build_prompt(ISSUE))
    assert getattr(result, "stop_reason", None) is None, result
    patch, test_touches = extract_patch(repo)
    assert "return a + b" in patch and ".loom" not in patch, patch
    assert test_touches == [], test_touches
    # patch must apply to a pristine copy and fix the bug there
    pristine = root / config / "pristine"
    shutil.copytree(repo, pristine)
    subprocess.check_call(["git", "-C", str(pristine), "checkout", "-q", "--", "."])
    subprocess.run(["git", "-C", str(pristine), "apply", "--check", "-"],
                   input=patch, text=True, check=True)
    subprocess.run(["git", "-C", str(pristine), "apply", "-"],
                   input=patch, text=True, check=True)
    ns: dict = {}
    exec((pristine / "calc.py").read_text(), ns)
    assert ns["add"](2, 3) == 5
    memory = scratch / ".loom" / "memory.md"
    return {
        "config": config,
        "tools": sorted(tools),
        "approvals": approvals,
        "output": result.output,
        "patch_lines": len(patch.splitlines()),
        "memory_written_outside_repo": memory.exists(),
        "_patch": patch,
        "_fingerprint": tool_fingerprint(agent),
    }


def mutations(good_row: dict, root: Path) -> dict[str, bool]:
    """Each corrupted variant must be rejected (True = correctly failed)."""
    iid = good_row["instance_id"]
    variants = {
        "missing_key": [{k: v for k, v in good_row.items() if k != "model_patch"}],
        "extra_gold_key": [{**good_row, "patch": "gold"}],
        "duplicate_id": [good_row, good_row],
        "unknown_id": [{**good_row, "instance_id": "nope__nope-1"}],
        "null_patch": [{**good_row, "model_patch": None}],
        "non_diff_patch": [{**good_row, "model_patch": "I fixed it, trust me"}],
        "truncated_hunk": [{**good_row, "model_patch":
                            "diff --git a/calc.py b/calc.py\n@@ -1 +1"}],
        "missing_instance": [],
    }
    out = {}
    for name, rows in variants.items():
        path = root / f"mut-{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out[name] = bool(validate_predictions(path, [iid]))
    return out


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="loom-swe-smoke-"))
    try:
        results = [asyncio.run(run_config(c, root)) for c in CONFIGS]
        # hand-built shell tools must match coding_agent's exactly
        coding_fp = next(r["_fingerprint"] for r in results if r["config"] == "coding")
        minus_fp = next(r["_fingerprint"] for r in results
                        if r["config"] == "coding_minus_planning")
        shell_match = all(minus_fp[k] == coding_fp[k] for k in minus_fp)
        assert shell_match
        assert next(r for r in results
                    if r["config"] == "coding_plus_filesystem"
                    )["memory_written_outside_repo"]
        rows = [{
            "instance_id": "smoke__calc-1",
            "model_name_or_path": f"loom-{r['config']}/scripted-smoke",
            "model_patch": r["_patch"],
        } for r in results[:1]]
        pred_path = root / "predictions.jsonl"
        write_predictions(pred_path, rows)
        good_errors = validate_predictions(pred_path, ["smoke__calc-1"])
        assert good_errors == [], good_errors
        # remote-generation option: tools= override of run_command/write_file
        # (ToolRegistry keeps the later duplicate) -- pin current behaviour
        from loom.core.tools import Tool
        from loom.harness import coding_agent as _ca
        async def _remote(command, cwd=None):
            return {"returncode": 0, "stdout": "remote", "stderr": "",
                    "timed_out": False}
        override = Tool("run_command", "remote", _remote, side_effect="execute",
                        requires_approval=True,
                        schema={"type": "object",
                                "properties": {"command": {"type": "array"}},
                                "required": ["command"]})
        probe = _ca(model=ScriptedModel([{"text": "x"}]), tools=[override],
                    workspace=root)
        remote_override = (
            list(probe.loop.registry._tools).count("run_command") == 1
            and probe.loop.registry._tools["run_command"].description == "remote"
        )
        assert remote_override
        mut = mutations(rows[0], root)
        assert all(mut.values()), mut
        summary = {
            "smoke": "swe-adapter-offline",
            "model": "ScriptedModel (zero cost, no network)",
            "configs": [{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in results],
            "shell_tools_match_coding_agent": shell_match,
            "remote_tool_override_keeps_later_duplicate": remote_override,
            "predictions_valid": True,
            "mutation_rejected": mut,
            "all_pass": True,
        }
        out = Path("bench/ablation-v3/pilot/swe-smoke.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
