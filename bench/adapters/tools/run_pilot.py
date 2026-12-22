"""Capped Lane B pilot runner.

Pilot plan (prereg head, no cherry-picking):
  tau2 retail tasks[:3] x configs [simple, planning] x 1 trial
  BFCL multi_turn_base[:3] + multi_turn_long_context[:3]
       x configs [simple, summarization] x 1 trial
Caps enforced: <=6 tasks, <=2 configs per benchmark; lane cumulative
tokens (agent + user-sim + judge, from existing JSONL + this run)
<= 1,200,000, checked before every session with a per-session reserve.
If the reserve would breach the cap, later sessions are skipped and
recorded as err="token_cap_skip" rows are NOT written (skip is reported
on stdout; only real sessions enter JSONL).

Upstream execution gate: refuses to import tau2/bfcl_eval without
--approve-upstream-execution (see README.md "Pilot approval gate").

Model key: read in-process from /home/ubuntu/.claude-code-router/config.json
sub2api provider, set into env for this process only, never printed/written.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TOKEN_CAP = 1_200_000
RESERVE_PER_SESSION = 150_000
REPO = Path(__file__).resolve().parents[3]
PREREG = REPO / "bench/ablation-v3/prereg"
OUT = REPO / "bench/ablation-v3/pilot/tools-pilot.jsonl"


def load_model_env() -> None:
    cfg = json.loads(Path("/home/ubuntu/.claude-code-router/config.json").read_text())
    provider = next(p for p in cfg["Providers"] if p["name"] == "sub2api")
    base = provider["api_base_url"].removesuffix("/chat/completions")
    os.environ["LOOM_MODEL_BASE_URL"] = base
    os.environ["LOOM_MODEL_API_KEY"] = provider["api_key"]
    os.environ["LOOM_MODEL"] = "gpt-5.6-sol"
    # tau2 LiteLLM routing for user simulator / judge (same endpoint)
    os.environ.setdefault("OPENAI_API_BASE", base)
    os.environ.setdefault("OPENAI_API_KEY", provider["api_key"])


def spent_tokens(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            total += row.get("tokens_in", 0) + row.get("tokens_out", 0)
            total += row.get("user_sim_tokens") or 0
            total += row.get("judge_tokens") or 0
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve-upstream-execution", action="store_true")
    ap.add_argument("--benchmark", choices=["tau2", "bfcl", "both"], default="both")
    ap.add_argument("--bfcl-data-dir", default=os.environ.get("BFCL_DATA_DIR", ""))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if not args.approve_upstream_execution:
        print("REFUSED: upstream execution not approved; see README pilot gate.")
        return 2

    from loom_session import JsonlWriter
    writer = JsonlWriter(args.out)
    load_model_env()
    run_id = f"lane-b-pilot-{uuid.uuid4().hex[:8]}"

    def cap_ok() -> bool:
        return spent_tokens(Path(args.out)) + RESERVE_PER_SESSION <= TOKEN_CAP

    if args.benchmark in ("bfcl", "both"):
        if not args.bfcl_data_dir:
            print("BFCL skipped: --bfcl-data-dir / BFCL_DATA_DIR not set")
        else:
            import bfcl_adapter
            prereg = json.loads((PREREG / "bfcl.json").read_text())
            plan = [(cat, tid) for cat in ("multi_turn_base", "multi_turn_long_context")
                    for tid in prereg["tasks"][cat][:3]]
            for config in ("simple", "summarization"):
                entries = {cat: bfcl_adapter.load_entries(args.bfcl_data_dir, cat)
                           for cat in ("multi_turn_base", "multi_turn_long_context")}
                for category, task_id in plan:
                    if not cap_ok():
                        print(f"token cap: skipping bfcl {config} {task_id}")
                        continue
                    entry = entries[category][task_id]
                    start = time.monotonic()
                    err, reward, usage = None, 0.0, {}
                    try:
                        usage = asyncio.run(bfcl_adapter.run_entry(entry, config))
                        verdict = bfcl_adapter.score_entry(
                            entry, entry["_ground_truth"], usage["decoded"],
                            category, f"{run_id}-{config}-{task_id}")
                        reward = 1.0 if verdict.get("valid") else 0.0
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    writer.write(
                        run_id=run_id, benchmark="bfcl", domain=category,
                        config=config, task_id=task_id, trial=0,
                        ok=err is None and reward == 1.0, reward=reward,
                        tokens_in=usage.get("tokens_in", 0),
                        tokens_out=usage.get("tokens_out", 0),
                        wall_s=round(time.monotonic() - start, 3),
                        steps=usage.get("steps", 0), err=err)

    if args.benchmark in ("tau2", "both"):
        # tau2 integration points vary by version (registry.register_agent,
        # TextRunConfig/RunConfig, run_tasks). Fail loudly with the exact
        # missing piece instead of guessing silently; verify against the
        # pinned v1.0.1 API on first approved run, then fill reward/usage
        # extraction from SimulationRun results.
        import tau2_adapter
        from tau2.registry import registry
        from tau2.run import run_tasks
        try:
            from tau2.data_model.simulation import TextRunConfig as RunConfig
        except ImportError:
            from tau2.data_model.simulation import RunConfig
        prereg = json.loads((PREREG / "tau2.json").read_text())
        task_ids = prereg["tasks"]["retail"][:3]
        for config in ("simple", "planning"):
            if not cap_ok():
                print(f"token cap: skipping tau2 {config}")
                continue
            name = f"loom_{config}"
            registry.register_agent(name, tau2_adapter.create_agent_factory(config))
            cfg = RunConfig(domain="retail", task_ids=task_ids, agent=name,
                            llm_agent="gpt-5.6-sol", llm_user="gpt-5.6-sol",
                            num_trials=1, max_concurrency=1,
                            save_to=f"{run_id}-{config}")
            start = time.monotonic()
            results = run_tasks(cfg)
            print(f"tau2 {config}: raw results type={type(results).__name__} "
                  f"wall={time.monotonic() - start:.1f}s; "
                  "extract per-task reward/usage into JSONL here after "
                  "verifying pinned-version result schema")
    print(f"done run_id={run_id} spent_tokens={spent_tokens(Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
