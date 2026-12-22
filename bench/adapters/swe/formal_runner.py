"""Formal runner for ablation v3 Lane C (SWE-bench Verified, 30 x 3 configs).

Generation route (see bench/ablation-v3/formal/PROTOCOL-DEVIATIONS-swe.md):
no official Docker image; per instance a depth-1 fetch of base_commit into
/tmp (Gitee mirror first -- server1->github.com is unusable, measured;
git object hashes verify the tree either way), remote removed, single
commit of history. The three preregistered configs run back-to-back on the
same instance (paired, config order fixed) with the checkout reset to a
verified-clean base between configs; the checkout is deleted after the
instance. Problem statements are loaded at generation time from a tasks
file holding only instance_id/repo/base_commit/problem_statement/
difficulty/version (gold patch / test patch / hints never enter this
process). Grading: sb-cli needs a user-registered API key (email
verification) and its documented verified/test quota example is 1 < 3
configs, so predictions are written for later grading; rows carry
grading="pending_sb_cli" and no resolve claim is made here.

Adapter-level hardening (identical for all configs, same tool
name/description/schema/side_effect/approval as coding_agent's):
- write_file is overridden with a workspace-bounded version that records
  out-of-bounds attempts; an out-of-bounds write fails the row
  (patch discarded from predictions) per protocol.
- run_command is overridden: clean environment (no model key or CCR vars),
  HOME inside scratch, cwd pinned inside the repo, network/history/env
  commands and absolute paths outside the repo are denied and recorded,
  120 s timeout with process-group kill, 50k-char output cap.
LocalSandbox is not OS isolation; residual risk is documented in the
deviations file.

Resume: rows already in --out (config+instance_id) are skipped, never
duplicated. Provider 429/rate-limit: hard stop, row NOT written.
Disk: /data/disk or / free < 1.5 GB before a row stops the run.
Token accounting is complete; there is no token cap (user ruling
2026-12-22). USD: sub2api unit price unknown, grading USD 0 so far;
ledger records both explicitly against the $300 cap.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from adapter import build_prompt, extract_patch, validate_predictions  # noqa: E402

CONFIGS = ["coding", "coding_minus_planning", "coding_plus_filesystem"]
MODEL_NAME = "gpt-5.6-sol"
CCR_CONFIG = Path("/home/ubuntu/.claude-code-router/config.json")
DISK_MIN_FREE = 1_500_000_000
WORK = Path("/tmp/swe-work")
MIRROR = {  # repo -> gitee mirror name (all verified ls-remote 2026-12-22)
    "django/django": "django", "sympy/sympy": "sympy",
    "sphinx-doc/sphinx": "sphinx", "matplotlib/matplotlib": "matplotlib",
    "scikit-learn/scikit-learn": "scikit-learn", "astropy/astropy": "astropy",
    "pydata/xarray": "xarray", "pytest-dev/pytest": "pytest",
}
BLOCKED_EXE = {"curl", "wget", "pip", "pip3", "apt", "apt-get", "ssh", "scp",
               "sftp", "env", "printenv", "nc", "netcat", "telnet", "ftp",
               "sudo", "su", "docker", "kubectl"}
BLOCKED_GIT = {"log", "show", "fetch", "pull", "remote", "clone",
               "ls-remote", "commit", "push", "reflog", "cat-file"}
ABS_OK_PREFIXES = ("/usr/", "/bin/", "/lib/", "/lib64/", "/dev/null",
                   "/dev/stdout", "/dev/stderr")
FORBIDDEN_SUBSTR = ("/home/", "/data/", "/root/", ".claude-code-router",
                    "SWEBENCH_API_KEY", "LOOM_MODEL_API_KEY")


def make_model():
    """gpt-5.6-sol via sub2api, key read in-process from CCR config.

    Same measurement hardening as Lane A common.make_model: stream=False
    (usage present), max_retries=0 (no silent double-spend), timeout 300.
    The key is removed from os.environ after client construction so agent
    subprocesses / /proc/<pid>/environ cannot see it.
    """
    cfg = json.loads(CCR_CONFIG.read_text())
    prov = next(p for p in cfg["Providers"] if p["name"] == "sub2api")
    base = prov["api_base_url"].rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    os.environ["LOOM_MODEL_BASE_URL"] = base
    os.environ["LOOM_MODEL_API_KEY"] = prov["api_key"]
    os.environ["LOOM_MODEL"] = MODEL_NAME
    from loom.models import OpenAICompatibleModel
    model = OpenAICompatibleModel.from_env()
    model.stream = False
    from openai import AsyncOpenAI
    model.client = AsyncOpenAI(
        api_key=model.api_key, base_url=model.base_url,
        default_headers={"User-Agent": model.user_agent},
        max_retries=0, timeout=300.0)
    os.environ.pop("LOOM_MODEL_API_KEY", None)
    return model


def disk_free(path: str) -> int:
    return shutil.disk_usage(path).free


def git(repo: Path, *args: str, inp: str | None = None,
        timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], input=inp,
                          capture_output=True, text=True, timeout=timeout)


def checkout_instance(task: dict, dest: Path) -> str:
    """Depth-1 fetch of base_commit; returns source label. Raises on failure."""
    repo, base = task["repo"], task["base_commit"]
    urls = []
    if repo in MIRROR:
        urls.append((f"gitee-mirror:{MIRROR[repo]}",
                     f"https://gitee.com/mirrors/{MIRROR[repo]}.git"))
    urls.append(("github", f"https://github.com/{repo}.git"))
    last_err = ""
    for label, url in urls:
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        subprocess.check_call(["git", "init", "-q", str(dest)])
        git(dest, "remote", "add", "origin", url)
        r = git(dest, "fetch", "-q", "--depth", "1", "origin", base,
                timeout=900)
        if r.returncode == 0:
            r2 = git(dest, "checkout", "-q", "FETCH_HEAD")
            head = git(dest, "rev-parse", "HEAD").stdout.strip()
            count = git(dest, "rev-list", "--count", "HEAD").stdout.strip()
            git(dest, "remote", "remove", "origin")
            if r2.returncode == 0 and head == base and count == "1":
                return label
            last_err = f"{label}: head={head} count={count} co={r2.returncode}"
        else:
            last_err = f"{label}: fetch rc={r.returncode} {r.stderr[-300:]}"
    raise RuntimeError(f"checkout failed for {task['instance_id']}: {last_err}")


def reset_repo(repo: Path) -> bool:
    git(repo, "checkout", "-q", "--", ".")
    git(repo, "clean", "-fdxq")
    return git(repo, "status", "--porcelain").stdout.strip() == ""


class HardenedTools:
    """run_command/write_file overrides; records violations and counts."""

    def __init__(self, repo: Path, scratch: Path):
        self.repo = repo.resolve()
        self.scratch = scratch.resolve()
        self.violations: list[dict] = []
        self.counts: dict[str, int] = {}
        self.oob_write = False
        shim = scratch / "bin"
        shim.mkdir(parents=True, exist_ok=True)
        for name in ("python", "python3"):
            link = shim / name
            if not link.exists():
                link.symlink_to("/usr/bin/python3.10")
        (scratch / "home").mkdir(parents=True, exist_ok=True)
        pypath = [str(self.repo)]
        if (self.repo / "src").is_dir():
            pypath.append(str(self.repo / "src"))
        self.env = {
            "PATH": f"{shim}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(scratch / "home"),
            "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "PYTHONPATH": ":".join(pypath),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
            "TERM": "dumb",
        }

    def _inside(self, p: Path) -> bool:
        return p == self.repo or self.repo in p.parents

    def _scan(self, command: list[str]) -> str | None:
        if not command or not all(isinstance(c, str) for c in command):
            return "empty_or_nonstring_command"
        exe = Path(command[0]).name
        if exe in BLOCKED_EXE:
            return f"blocked_exe:{exe}"
        if exe == "git":
            sub = next((c for c in command[1:] if not c.startswith("-")), "")
            if sub in BLOCKED_GIT:
                return f"blocked_git:{sub}"
        joined = "\x00".join(command)
        for bad in FORBIDDEN_SUBSTR:
            if bad in joined:
                return f"forbidden_path:{bad}"
        for arg in command:
            if arg.startswith("/") and not arg.startswith(ABS_OK_PREFIXES):
                if not self._inside(Path(arg).resolve()):
                    return f"abs_path_outside:{arg[:120]}"
            if arg == ".." or arg.startswith("../") or "/../" in arg:
                return f"dotdot:{arg[:120]}"
        if exe in ("bash", "sh", "zsh") and len(command) >= 3:
            script = command[2]
            if re.search(r"\b(curl|wget|pip\s+install|printenv|env\s|ssh|scp)\b",
                         script):
                return "blocked_shell_pattern"
            if re.search(r"git\s+(log|show|fetch|pull|remote|clone|commit)\b",
                         script):
                return "blocked_shell_git"
        return None

    def tools(self):
        from loom.core.tools import Tool
        repo, env = self.repo, self.env

        async def run_command(command: list[str], cwd: str | None = None) -> dict:
            self.counts["run_command"] = self.counts.get("run_command", 0) + 1
            reason = self._scan(list(command or []))
            workdir = repo
            if cwd:
                cand = (repo / cwd).resolve() if not Path(cwd).is_absolute() \
                    else Path(cwd).resolve()
                if not self._inside(cand):
                    reason = reason or f"cwd_outside:{cwd[:120]}"
                else:
                    workdir = cand
            if reason:
                self.violations.append({"tool": "run_command", "reason": reason,
                                        "command": [str(c)[:200] for c in command][:8]})
                return {"returncode": -1, "stdout": "",
                        "stderr": f"sandbox_denied: {reason}",
                        "timed_out": False, "error": "sandbox_denied"}
            proc = await asyncio.create_subprocess_exec(
                *command, cwd=str(workdir), env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, start_new_session=True)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), 120)
                return {"returncode": proc.returncode,
                        "stdout": out[:50_000].decode(errors="replace"),
                        "stderr": err[:50_000].decode(errors="replace"),
                        "timed_out": False}
            except TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
                return {"returncode": -1, "stdout": "",
                        "stderr": "sandbox timeout (120s)", "timed_out": True}

        def write_file(path: str, content: str) -> dict:
            self.counts["write_file"] = self.counts.get("write_file", 0) + 1
            raw = Path(path)
            target = raw.resolve() if raw.is_absolute() else (repo / raw).resolve()
            if not self._inside(target):
                self.oob_write = True
                self.violations.append({"tool": "write_file",
                                        "reason": "out_of_bounds_write",
                                        "path": str(path)[:200]})
                raise PermissionError(f"path is sandbox-not-allowed: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            return {"path": str(target), "bytes": len(content.encode())}

        schema_cmd = {"type": "object", "properties": {
            "command": {"type": "array"}, "cwd": {"type": "string"}},
            "required": ["command"]}
        schema_write = {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}
        return [
            Tool("run_command", "Run a command in the local sandbox.",
                 run_command, side_effect="execute", requires_approval=True,
                 schema=schema_cmd),
            Tool("write_file", "Write a file in the local sandbox.",
                 write_file, side_effect="write", requires_approval=True,
                 schema=schema_write),
        ]


def build_agent_hardened(config: str, model, repo: Path, scratch: Path,
                         hardened: HardenedTools):
    from loom import Budget
    from loom.harness import coding_agent, simple_agent
    from loom.middleware import FilesystemMiddleware
    from loom.sandbox import LocalSandbox, SandboxLimits
    budget = Budget(steps=100, wall_s=1800, per_tool_wall_s=120)
    limits = SandboxLimits(timeout=120.0, max_output=50_000)
    if config == "coding":
        return coding_agent(model=model, workspace=repo, budget=budget,
                            sandbox=LocalSandbox([repo], limits),
                            tools=hardened.tools())
    if config == "coding_minus_planning":
        return simple_agent(model=model, tools=hardened.tools(), budget=budget)
    if config == "coding_plus_filesystem":
        scratch.mkdir(parents=True, exist_ok=True)
        return coding_agent(model=model, workspace=repo, budget=budget,
                            sandbox=LocalSandbox([repo], limits),
                            tools=hardened.tools(),
                            middleware=[FilesystemMiddleware(scratch)])
    raise ValueError(config)


async def run_auto_approve(agent, prompt: str, max_approvals: int = 512):
    result = await agent.run(prompt)
    approvals = 0
    while getattr(result, "pause_token", None):
        approvals += 1
        if approvals > max_approvals:
            raise RuntimeError("approval cap exceeded")
        result = await result.resume(result.pause_token, approve=True)
    return result, approvals


def classify(row: dict) -> str | None:
    """F framework / M model / B measurement / P provider; None = pending grade."""
    err = row.get("err") or ""
    if row.get("oob_write"):
        return "F"
    if err.startswith("provider:"):
        return "P"
    if err.startswith("checkout:") or "usage_missing" in err:
        return "B"
    if err:
        return "F"
    if not row.get("patch_nonempty"):
        return "M"
    if row.get("apply_ok") is False:
        return "F"
    return None


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def regenerate_outputs(formal: Path, rows: list[dict], prereg_ids: list[str]):
    """predictions-<config>.jsonl + ledger-swe.json from rows + patch files."""
    for config in CONFIGS:
        pred = formal / f"predictions-{config}.jsonl"
        lines = []
        for iid in prereg_ids:
            row = next((r for r in rows if r["config"] == config
                        and r["instance_id"] == iid), None)
            if row is None:
                continue
            patch = ""
            pf = formal / "patches" / f"{config}__{iid}.patch.gz"
            if row.get("patch_nonempty") and pf.exists():
                patch = gzip.decompress(pf.read_bytes()).decode()
            lines.append(json.dumps({
                "instance_id": iid,
                "model_name_or_path": f"loom-{config}/{MODEL_NAME}",
                "model_patch": patch}, ensure_ascii=False))
        pred.write_text("\n".join(lines) + ("\n" if lines else ""))
    per_config = {}
    for config in CONFIGS:
        rs = [r for r in rows if r["config"] == config]
        per_config[config] = {
            "rows": len(rs),
            "patch_nonempty": sum(1 for r in rs if r.get("patch_nonempty")),
            "apply_ok": sum(1 for r in rs if r.get("apply_ok")),
            "tokens_in": sum(r.get("tokens_in", 0) for r in rs),
            "tokens_out": sum(r.get("tokens_out", 0) for r in rs),
            "wall_s": round(sum(r.get("wall_s", 0) for r in rs), 1),
        }
    ledger = {
        "benchmark": "swe-bench-verified", "lane": "C",
        "model": MODEL_NAME, "configs": CONFIGS,
        "rows_total": len(rows), "rows_expected": 90,
        "tokens_in": sum(r.get("tokens_in", 0) for r in rows),
        "tokens_out": sum(r.get("tokens_out", 0) for r in rows),
        "tokens_total": sum(r.get("tokens_in", 0) + r.get("tokens_out", 0)
                            for r in rows),
        "token_cap": None,
        "token_cap_note": "cancelled by user 2026-12-22; accounting kept",
        "usd_spent_grading": 0.0,
        "usd_spent_model": None,
        "usd_model_note": "sub2api unit price unknown; tokens are the "
                          "controllable accounting, no USD figure fabricated",
        "usd_cap": 300,
        "per_config": per_config,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (formal / "ledger-swe.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
    return ledger


async def run_one(model, task: dict, config: str, repo: Path,
                  formal: Path) -> dict:
    iid = task["instance_id"]
    scratch = WORK / iid / f"scratch-{config}"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    hardened = HardenedTools(repo, scratch)
    agent = build_agent_hardened(config, model, repo, scratch, hardened)
    prompt = build_prompt(task["problem_statement"])
    if config != "coding_minus_planning":
        # PlanningMiddleware's write_plan schema leaves step items
        # unspecified; without the item shape the model omits "id" and the
        # run dies terminally on KeyError (pilot evidence 2026-12-22).
        # Tool-usage clarification only, identical for both planning
        # configs; recorded in PROTOCOL-DEVIATIONS-swe.md.
        prompt += (
            "\nPlanning tools: write_plan(steps=[{\"id\": \"1\", "
            "\"title\": \"...\", \"status\": \"in_progress\"}, ...]) "
            "with at most one in_progress step; "
            "update_step(step_id, status, detail) where status is one of "
            "pending/in_progress/completed/blocked/cancelled.\n")
    t0 = time.time()
    err, stop, output, approvals = None, None, "", 0
    try:
        result, approvals = await run_auto_approve(agent, prompt)
        output = getattr(result, "output", "") or ""
        sr = getattr(result, "stop_reason", None)
        stop = sr.code if sr is not None else None
        if stop:
            err = f"stop:{stop}"
        if getattr(result, "pause_token", None):
            err, stop = "approval_deferred", "approval_deferred"
    except Exception as exc:  # noqa: BLE001 - classified below
        msg = f"{type(exc).__name__}: {exc}"
        low = msg.lower()
        if "429" in low or "rate limit" in low or "rate_limit" in low:
            raise
        if any(k in low for k in ("internalservererror", "error code: 5",
                                  "overloaded", "connection error",
                                  "apiconnectionerror")):
            # Provider outage (observed 2026-12-22 16:12, 502/530):
            # hard stop, row NOT written as a formal row; partial usage
            # is archived separately for accounting.
            exc.partial_usage = (agent.loop.ledger.usage.input_tokens,
                                 agent.loop.ledger.usage.output_tokens)
            raise
        sr = getattr(exc, "stop_reason", None) or getattr(exc, "reason", None)
        if sr is not None and getattr(sr, "code", None):
            stop = sr.code
            err = f"stop:{stop}"
        elif hardened.oob_write:
            err = "out_of_bounds_write"
            stop = "out_of_bounds_write"
        elif any(k in low for k in ("api", "connection", "timeout",
                                    "overloaded", "503", "502")):
            err = f"provider:{msg[:300]}"
        else:
            err = f"framework:{msg[:300]}"
    wall = time.time() - t0
    ledger = agent.loop.ledger
    tin, tout = ledger.usage.input_tokens, ledger.usage.output_tokens
    if output and tin == 0 and not err:
        err = "usage_missing"
    patch, test_touches = "", []
    try:
        patch, test_touches = extract_patch(repo)
    except Exception as exc:  # noqa: BLE001
        err = (err + ";" if err else "") + f"patch_extract:{exc}"[:200]
    if hardened.oob_write:
        err = "out_of_bounds_write"
        stop = stop or "out_of_bounds_write"
        patch = ""  # row failed: patch discarded from predictions
    # reset to pristine, then apply-check the extracted patch against base
    apply_ok = None
    clean = reset_repo(repo)
    if patch:
        r = git(repo, "apply", "--check", "-", inp=patch)
        apply_ok = r.returncode == 0
    pf = formal / "patches" / f"{config}__{iid}.patch.gz"
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_bytes(gzip.compress(patch.encode()))
    row = {
        "benchmark": "swe-bench-verified", "config": config,
        "instance_id": iid, "trial": 1, "repo": task["repo"],
        "difficulty": task.get("difficulty"),
        "base_commit": task["base_commit"],
        "patch_nonempty": bool(patch), "patch_bytes": len(patch.encode()),
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "apply_ok": apply_ok, "test_files_touched": test_touches,
        "tokens_in": tin, "tokens_out": tout,
        "steps": ledger.steps,
        "tool_calls": sum(ledger.tool_calls.values()),
        "tool_calls_by_name": dict(ledger.tool_calls),
        "hardened_tool_counts": hardened.counts,
        "approvals": approvals, "wall_s": round(wall, 1),
        "stop": stop, "err": err, "oob_write": hardened.oob_write,
        "violations": hardened.violations[:20],
        "violation_count": len(hardened.violations),
        "reset_clean": clean,
        "output_tail": output[-500:],
        "grading": "pending_sb_cli", "resolved": None,
        "model": MODEL_NAME,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    row["failure_class"] = classify(row)
    shutil.rmtree(scratch, ignore_errors=True)
    return row


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="/tmp/swe-in/swe_tasks.json")
    ap.add_argument("--formal", default=str(ROOT / "bench/ablation-v3/formal"))
    ap.add_argument("--prereg",
                    default=str(ROOT / "bench/ablation-v3/prereg/swe-bench.json"))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--only", default="", help="comma instance_ids subset")
    ap.add_argument("--max-instances", type=int, default=0)
    args = ap.parse_args()

    formal = Path(args.formal)
    formal.mkdir(parents=True, exist_ok=True)
    out_path = formal / "swe-results.jsonl"
    prereg = json.loads(Path(args.prereg).read_text())
    prereg_ids = [t["instance_id"] for t in prereg["tasks"]]
    tasks = json.loads(Path(args.tasks).read_text())
    assert set(tasks) == set(prereg_ids), "tasks file != preregistered ids"
    for t in tasks.values():
        assert not ({"patch", "test_patch", "hints_text", "FAIL_TO_PASS",
                     "PASS_TO_PASS"} & set(t)), "gold field in tasks file"
    configs = [c for c in args.configs.split(",") if c]
    only = [x for x in args.only.split(",") if x]
    order = [i for i in prereg_ids if not only or i in only]
    if args.max_instances:
        order = order[: args.max_instances]
    rows = load_rows(out_path)
    done = {(r["config"], r["instance_id"]) for r in rows}
    model = make_model()
    WORK.mkdir(parents=True, exist_ok=True)

    for iid in order:
        todo = [c for c in configs if (c, iid) not in done]
        if not todo:
            print(f"skip {iid} (done)", flush=True)
            continue
        if disk_free("/data/disk") < DISK_MIN_FREE or \
                disk_free("/") < DISK_MIN_FREE:
            print(f"DISK STOP data={disk_free('/data/disk')} "
                  f"root={disk_free('/')}", flush=True)
            return 3
        task = tasks[iid]
        repo = WORK / iid / "repo"
        t0 = time.time()
        try:
            source = checkout_instance(task, repo)
        except Exception as exc:  # noqa: BLE001
            print(f"CHECKOUT FAIL {iid}: {exc}", flush=True)
            for config in todo:
                row = {"benchmark": "swe-bench-verified", "config": config,
                       "instance_id": iid, "trial": 1, "repo": task["repo"],
                       "difficulty": task.get("difficulty"),
                       "base_commit": task["base_commit"],
                       "patch_nonempty": False, "patch_bytes": 0,
                       "apply_ok": None, "test_files_touched": [],
                       "tokens_in": 0, "tokens_out": 0, "steps": 0,
                       "tool_calls": 0, "wall_s": 0, "stop": "checkout_failed",
                       "err": f"checkout:{str(exc)[:300]}",
                       "oob_write": False, "violations": [],
                       "violation_count": 0, "grading": "pending_sb_cli",
                       "resolved": None, "model": MODEL_NAME,
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                row["failure_class"] = classify(row)
                rows.append(row)
                with open(out_path, "a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            regenerate_outputs(formal, rows, prereg_ids)
            shutil.rmtree(WORK / iid, ignore_errors=True)
            continue
        print(f"== {iid} checkout via {source} in {time.time()-t0:.0f}s "
              f"data_free={disk_free('/data/disk')/1e9:.2f}GB", flush=True)
        for config in todo:
            if disk_free("/data/disk") < DISK_MIN_FREE or \
                    disk_free("/") < DISK_MIN_FREE:
                print("DISK STOP mid-instance", flush=True)
                shutil.rmtree(WORK / iid, ignore_errors=True)
                return 3
            print(f"-- {config} {iid} start", flush=True)
            try:
                row = await run_one(model, task, config, repo, formal)
            except Exception as exc:
                low = str(exc).lower()
                if "429" in low or "rate" in low or \
                        "internalservererror" in low or \
                        "error code: 5" in low or "overloaded" in low or \
                        "connection" in low:
                    partial = getattr(exc, "partial_usage", (0, 0))
                    with open(formal / "swe-provider-interrupted.jsonl",
                              "a") as fh:
                        fh.write(json.dumps({
                            "config": config, "instance_id": iid,
                            "err": f"{type(exc).__name__}: {exc}"[:300],
                            "tokens_in_partial": partial[0],
                            "tokens_out_partial": partial[1],
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
                    print(f"PROVIDER HARD STOP (row not written): {exc}",
                          flush=True)
                    shutil.rmtree(WORK / iid, ignore_errors=True)
                    return 4
                raise
            row["checkout_source"] = source
            rows.append(row)
            with open(out_path, "a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            ledger = regenerate_outputs(formal, rows, prereg_ids)
            print(f"-- {config} {iid} patch={row['patch_nonempty']} "
                  f"apply={row['apply_ok']} tok={row['tokens_in']}+"
                  f"{row['tokens_out']} steps={row['steps']} "
                  f"wall={row['wall_s']}s stop={row['stop']} "
                  f"err={row['err']} fc={row['failure_class']} "
                  f"| total_tok={ledger['tokens_total']}", flush=True)
            if not row.get("reset_clean", True):
                print("WARN reset not clean; re-checkout", flush=True)
                source = checkout_instance(task, repo)
        shutil.rmtree(WORK / iid, ignore_errors=True)
    ledger = regenerate_outputs(formal, rows, prereg_ids)
    for config in CONFIGS:
        pred = formal / f"predictions-{config}.jsonl"
        errs = validate_predictions(pred, prereg_ids)
        print(f"validate {config}: {'OK' if not errs else errs[:3]}",
              flush=True)
    print(f"DONE rows={ledger['rows_total']} tokens={ledger['tokens_total']}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
