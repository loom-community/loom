"""LOOM coding-preset adapter for SWE-bench Verified (Stage 0 design + smoke).

Three preregistered configs, identical model / prompt / budget / shell tools,
only the middleware stack varies:

  coding                    loom.harness.coding_agent
                            = PlanningMiddleware + run_command/write_file
                              (approval-gated; reading files is `cat` via
                              run_command -- there is no read_file tool)
  coding_minus_planning     hand-built stack: loom.harness.simple_agent with
                            byte-identical copies of coding_agent's two shell
                            tools and no middleware. This is the
                            "simple+shell" arm; it exists because
                            coding_agent has no switch to drop planning.
  coding_plus_filesystem    coding_agent + FilesystemMiddleware rooted at a
                            scratch dir OUTSIDE the repo (adds read_memory /
                            write_memory and [loom:memory] injection).
                            Rooting it inside the repo would (a) inject the
                            repo's AGENTS.md if present and (b) write
                            .loom/memory.md into the worktree, polluting
                            the extracted patch.

AgentLoop also auto-adds a read_artifact tool to every config.

Approval: run_command / write_file / write_memory carry
requires_approval=True, so every distinct gated call pauses the loop with a
DeferredToolRequests. In a benchmark container there is no human approver;
run_with_auto_approve() resumes with approve=True and counts approvals.
PolicyMode.DONT_ASK is NOT usable here: Policy.check denies non-read tools
under DONT_ASK. DEFAULT + auto-resume is the intended path, and the approval
count is recorded per run as a manipulation check.

Patch extraction: `git add -A` (excluding .loom/, __pycache__, *.pyc) then
`git diff --cached`, then `git reset`. Plain `git diff HEAD` would silently
drop newly created files. Test-file touches are flagged in the manifest,
not stripped (the official harness resets test files before applying the
test patch; stripping here would hide agent behaviour).

Predictions format (official harness / sb-cli): JSONL, one object per line,
{"instance_id", "model_name_or_path", "model_patch"} where model_patch is a
unified diff string ("" = no patch, counts unresolved). validate_predictions
is deliberately stricter than the harness (null patch, extra keys, duplicate
or unknown instance_ids all fail) so format bugs surface before submission.

This module performs no network or model calls by itself; the caller injects
the model. Formal generation additionally needs, per instance, a checkout at
base_commit inside the official SWE-bench image (or equivalent) -- see
bench/ablation-v3/pilot/LANE-C-REPORT.md for the execution-site decision.
The problem_statement must be loaded at generation time from the dataset;
it is intentionally not stored in the preregistration file.

Remote-generation caveat: coding_agent's write_file writes to the local
filesystem, not through the sandbox, so running the agent outside a cloud
sandbox while tools execute inside it does not work as-is. Either run the
agent inside the container/sandbox (model key enters that environment --
fine on the user's own Mac, a secret-exposure decision on third-party
cloud), override run_command/write_file via tools= (ToolRegistry silently
keeps the later duplicate; smoke.py pins this), or land an upstream LOOM
change making write_file sandbox-aware before the formal run.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from loom import Budget
from loom.core.tools import Tool
from loom.harness import coding_agent, simple_agent
from loom.middleware import FilesystemMiddleware
from loom.sandbox import LocalSandbox, SandboxLimits

CONFIGS = ("coding", "coding_minus_planning", "coding_plus_filesystem")

# Same budget for every config. 100 steps / 30 min wall is a Stage-0 proposal
# to be calibrated by pilot; mini-swe-agent's SWE-bench config uses a
# 250-step / $3-per-instance cap. Token cap is left to the caller's cost
# accounting because sub2api unit prices are not yet pinned (see report).
DEFAULT_BUDGET = Budget(steps=100, wall_s=1800, per_tool_wall_s=120)

# Identical for every config. LocalSandbox defaults (30 s, 1M chars) are
# wrong for SWE-bench: test runs exceed 30 s, and one `cat` of a large file
# could inject ~250k tokens into context. 50k chars caps observation size.
SANDBOX_LIMITS = SandboxLimits(timeout=120.0, max_output=50_000)

PROMPT_TEMPLATE = """\
You are fixing a bug in the repository checked out in the current working
directory. The issue to resolve is:

<issue>
{problem_statement}
</issue>

Tools: run_command(command: list[str]) executes a command in the repo
(use it to explore: `ls`, `grep -rn`, `cat` files -- there is no dedicated
read tool), and write_file(path, content) writes a whole file. Prefer small,
targeted edits: read the relevant file first, then rewrite it with the fix.

Rules:
- Fix the issue with the smallest change that addresses the root cause.
- Do not modify test files.
- You may run the existing relevant tests with run_command to check your fix.
- Do not use the network, do not pip install, do not look at git history
  beyond the current checkout (no `git log`/`git show` of other commits).
- When the fix is complete, stop calling tools and reply with a one-paragraph
  summary of what you changed.
"""


def build_prompt(problem_statement: str) -> str:
    return PROMPT_TEMPLATE.format(problem_statement=problem_statement.strip())


def _shell_tools(workspace: Path) -> list[Tool]:
    """Byte-identical copies of coding_agent's tools (see loom/harness).

    Kept in sync by smoke.py, which asserts name/description/schema/
    side_effect/requires_approval equality against coding_agent's registry.
    """
    sandbox = LocalSandbox([workspace], SANDBOX_LIMITS)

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

    return [
        Tool("run_command", "Run a command in the local sandbox.", run_command,
             side_effect="execute", requires_approval=True,
             schema={"type": "object", "properties": {
                 "command": {"type": "array"}, "cwd": {"type": "string"}},
                 "required": ["command"]}),
        Tool("write_file", "Write a file in the local sandbox.", write_file,
             side_effect="write", requires_approval=True,
             schema={"type": "object", "properties": {
                 "path": {"type": "string"}, "content": {"type": "string"}},
                 "required": ["path", "content"]}),
    ]


def build_agent(config: str, model, repo: Path, scratch: Path,
                budget: Budget | None = None):
    """Assemble one config. `scratch` must be outside `repo`."""
    repo, scratch = Path(repo).resolve(), Path(scratch).resolve()
    assert repo not in scratch.parents and scratch != repo, "scratch inside repo"
    budget = budget or DEFAULT_BUDGET
    if config == "coding":
        return coding_agent(model=model, workspace=repo, budget=budget,
                            sandbox=LocalSandbox([repo], SANDBOX_LIMITS))
    if config == "coding_minus_planning":
        return simple_agent(model=model, tools=_shell_tools(repo), budget=budget)
    if config == "coding_plus_filesystem":
        scratch.mkdir(parents=True, exist_ok=True)
        return coding_agent(
            model=model, workspace=repo, budget=budget,
            sandbox=LocalSandbox([repo], SANDBOX_LIMITS),
            middleware=[FilesystemMiddleware(scratch)],
        )
    raise ValueError(f"unknown config: {config}")


async def run_with_auto_approve(agent, prompt: str, max_approvals: int = 512):
    """Run to a terminal result, auto-approving gated tool calls.

    Returns (result, approvals). Raises if approvals exceed the cap, which
    would indicate an approval loop rather than progress.
    """
    result = await agent.run(prompt)
    approvals = 0
    while getattr(result, "pause_token", None):
        approvals += 1
        if approvals > max_approvals:
            raise RuntimeError("approval cap exceeded")
        result = await result.resume(result.pause_token, approve=True)
    return result, approvals


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT
    )


_EXCLUDES = [":(exclude).loom", ":(exclude)**/__pycache__", ":(exclude)*.pyc"]
_TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]+\.py$|_test\.py$")


def extract_patch(repo: Path) -> tuple[str, list[str]]:
    """Return (unified diff vs HEAD incl. new files, touched test paths)."""
    repo = Path(repo)
    _git(repo, "add", "-A", "--", ".", *_EXCLUDES)
    try:
        patch = _git(repo, "diff", "--cached", "--no-color")
        names = _git(repo, "diff", "--cached", "--name-only").splitlines()
    finally:
        _git(repo, "reset", "-q")
    return patch, [n for n in names if _TEST_RE.search(n)]


def write_predictions(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps({
                "instance_id": row["instance_id"],
                "model_name_or_path": row["model_name_or_path"],
                "model_patch": row["model_patch"],
            }, ensure_ascii=False) + "\n")


_HUNK_RE = re.compile(r"^@@ -\d+(,\d+)? \+\d+(,\d+)? @@", re.M)


def validate_predictions(path: Path, expected_ids: list[str]) -> list[str]:
    """Return a list of format errors ([] = valid). Stricter than harness."""
    errors: list[str] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            errors.append(f"line {lineno}: blank line")
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSON ({exc.msg})")
            continue
        if set(obj) != {"instance_id", "model_name_or_path", "model_patch"}:
            errors.append(f"line {lineno}: keys {sorted(obj)} != required 3 keys")
            continue
        iid = obj["instance_id"]
        if not isinstance(iid, str) or iid not in expected_ids:
            errors.append(f"line {lineno}: unknown instance_id {iid!r}")
        if iid in seen:
            errors.append(f"line {lineno}: duplicate instance_id {iid}")
        seen.add(iid)
        if not isinstance(obj["model_name_or_path"], str) or not obj["model_name_or_path"]:
            errors.append(f"line {lineno}: model_name_or_path must be non-empty str")
        patch = obj["model_patch"]
        if not isinstance(patch, str):
            errors.append(f"line {lineno}: model_patch must be str, got {type(patch).__name__}")
        elif patch:
            if "diff --git " not in patch or not _HUNK_RE.search(patch):
                errors.append(f"line {lineno}: model_patch is not a unified diff")
            if "\x00" in patch:
                errors.append(f"line {lineno}: model_patch contains NUL")
    missing = [i for i in expected_ids if i not in seen]
    if missing:
        errors.append(f"missing predictions for {missing}")
    return errors
