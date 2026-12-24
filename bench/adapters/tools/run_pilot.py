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
        # Verified against pinned tau2 v1.0.1 (fc0055dc): registry
        # .register_agent_factory(factory, name), TextRunConfig,
        # runner.get_tasks / runner.run_tasks(config, tasks) -> Results
        # with .simulations (reward_info.reward, duration, messages).
        # One task per run_tasks call so the token cap is checked before
        # every session. max_retries=0 (stock 3) to protect the pilot cap;
        # recorded as a pilot deviation. Agent tokens come from the LOOM
        # session ledger via session_sink; user-sim tokens from UserMessage
        # usage; judge_tokens stays null (NL judge usage is not surfaced;
        # pilot tasks 5/11/12 have empty nl_assertions, so no judge call).
        import tau2_adapter
        from tau2.data_model.simulation import TextRunConfig
        from tau2.registry import registry
        from tau2.runner import get_tasks
        from tau2.runner.batch import run_tasks as tau2_run_tasks
        prereg = json.loads((PREREG / "tau2.json").read_text())
        task_ids = prereg["tasks"]["retail"][:3]
        tasks = {t.id: t for t in get_tasks(
            "retail", task_split_name="base", task_ids=task_ids)}
        base_url = os.environ["LOOM_MODEL_BASE_URL"]
        api_key = os.environ["LOOM_MODEL_API_KEY"]
        for config in ("simple", "planning"):
            sessions: list = []
            name = f"loom_{config}_{run_id}"
            registry.register_agent_factory(
                tau2_adapter.create_agent_factory(
                    config, session_sink=sessions), name)
            for task_id in task_ids:
                if not cap_ok():
                    print(f"token cap: skipping tau2 {config} {task_id}")
                    continue
                cfg = TextRunConfig(
                    domain="retail", task_ids=[task_id], agent=name,
                    llm_agent="gpt-5.6-sol",
                    llm_user="openai/gpt-5.6-sol",
                    # LiteLLM rejects temperature=0 for gpt-5 models;
                    # user-sim temperature=1 is a recorded deviation
                    # from stock tau2 default 0.0.
                    llm_args_user={"temperature": 1.0,
                                   "api_base": base_url,
                                   "api_key": api_key},
                    num_trials=1, max_concurrency=1, seed=20261222,
                    max_retries=0, hallucination_retries=0,
                    timeout=1200.0, log_level="WARNING")
                before = len(sessions)
                start = time.monotonic()
                err, reward, sim = None, 0.0, None
                try:
                    results = tau2_run_tasks(
                        cfg, [tasks[task_id]], console_display=False)
                    sim = results.simulations[0]
                    if sim.reward_info is None:
                        err = f"no reward_info; termination={sim.termination_reason}"
                    else:
                        reward = float(sim.reward_info.reward)
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                session = sessions[-1] if len(sessions) > before else None
                user_sim_tokens = None
                termination = None
                reward_breakdown = None
                if sim is not None:
                    termination = str(sim.termination_reason)
                    if sim.reward_info is not None and sim.reward_info.reward_breakdown:
                        reward_breakdown = {
                            str(k): v for k, v in
                            sim.reward_info.reward_breakdown.items()}
                    total = 0
                    seen = False
                    for m in (sim.messages or []):
                        usage = getattr(m, "usage", None)
                        if usage and getattr(m, "role", None) == "user":
                            seen = True
                            total += (usage.get("prompt_tokens", 0)
                                      + usage.get("completion_tokens", 0))
                    user_sim_tokens = total if seen else None
                writer.write(
                    run_id=run_id, benchmark="tau2", domain="retail",
                    config=config, task_id=task_id, trial=0,
                    ok=err is None and reward == 1.0, reward=reward,
                    tokens_in=session.tokens_in if session else 0,
                    tokens_out=session.tokens_out if session else 0,
                    wall_s=round(time.monotonic() - start, 3),
                    steps=session.ledger_steps if session else 0, err=err,
                    user_sim_tokens=user_sim_tokens, judge_tokens=None,
                    termination_reason=termination,
                    reward_breakdown=reward_breakdown)
                print(f"tau2 {config} task={task_id} reward={reward} "
                      f"err={err} spent={spent_tokens(Path(args.out))}",
                      flush=True)
    print(f"done run_id={run_id} spent_tokens={spent_tokens(Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
