"""Lane B formal runner: tau2 (450 sessions) + BFCL v3 multi-turn (300).

Protocol = pilot protocol (run_pilot.py) scaled to the preregistered lists,
with these formal-run decisions (see
bench/ablation-v3/formal/PROTOCOL-DEVIATIONS-tools.md):
- NL-assertion judge model (gpt-4.1-2025-04-14, hardcoded upstream) is
  unreachable on the sub2api endpoint. NLAssertionsEvaluator is monkeypatched
  in-process: tasks with non-empty nl_assertions in the reward basis return a
  placeholder 1.0 that is EXCLUDED from the reported reward; the row is
  flagged nl_unjudged=true, subscores.nl=null, reward_official=null.
  Reported reward/ok = product of non-NL basis components (retail: DB;
  airline: DB x COMMUNICATE). No substitute judge is used.
- Queue order is balanced across the 12 (benchmark, domain, config) cells
  (proportional interleave) so any partial stop is interpretable; task order
  within a domain is a deterministic seed-20261222 shuffle, identical across
  configs (paired comparison); tau2 trials of one task run consecutively.
- Resumable/dedup: existing (benchmark, domain, config, task_id, trial) rows
  in the JSONL are skipped, including error rows (no silent retries).
- Token accounting only, no cap (user lifted the token budget 2026-12-22);
  agent / user-sim / judge tokens are recorded separately per row and in
  formal/ledger-tools.json. Disk guard: stop before a session if
  /data/disk free < 1.5GB. Concurrency 1.
- Per-session timeouts: tau2 1200s (TextRunConfig.timeout, as pilot),
  BFCL 900s (asyncio wait_for); timeouts are recorded as rows, never dropped.
- Model key: read in-process from CCR config (same as pilot), env only,
  never printed or written.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import json
import os
import random
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

REPO = Path(__file__).resolve().parents[3]
PREREG = REPO / "bench/ablation-v3/prereg"
FORMAL = REPO / "bench/ablation-v3/formal"
OUT = FORMAL / "tools-results.jsonl"
TRACES = FORMAL / "traces-tools"
LEDGER = FORMAL / "ledger-tools.json"
PILOT_TOKENS = 343_745  # lane pilot accounted spend (tools-pilot.jsonl)
SEED = 20261222
DISK_MIN_FREE = int(1.5 * 1024**3)


def load_model_env() -> None:
    cfg = json.loads(Path("/home/ubuntu/.claude-code-router/config.json").read_text())
    provider = next(p for p in cfg["Providers"] if p["name"] == "sub2api")
    base = provider["api_base_url"].removesuffix("/chat/completions")
    os.environ["LOOM_MODEL_BASE_URL"] = base
    os.environ["LOOM_MODEL_API_KEY"] = provider["api_key"]
    os.environ["LOOM_MODEL"] = "gpt-5.6-sol"
    os.environ.setdefault("OPENAI_API_BASE", base)
    os.environ.setdefault("OPENAI_API_KEY", provider["api_key"])


def build_queue() -> list[dict]:
    tau2 = json.loads((PREREG / "tau2.json").read_text())
    bfcl = json.loads((PREREG / "bfcl.json").read_text())
    cells: list[list[dict]] = []
    for domain in ("retail", "airline"):
        ids = list(tau2["tasks"][domain])
        random.Random(SEED).shuffle(ids)  # same order for every config
        for config in tau2["configs"]:
            cells.append([
                {"benchmark": "tau2", "domain": domain, "config": config,
                 "task_id": tid, "trial": trial}
                for tid in ids for trial in range(tau2["trials_per_task"])])
    for domain in ("multi_turn_base", "multi_turn_long_context"):
        ids = list(bfcl["tasks"][domain])
        random.Random(SEED).shuffle(ids)
        for config in bfcl["configs"]:
            cells.append([
                {"benchmark": "bfcl", "domain": domain, "config": config,
                 "task_id": tid, "trial": 0} for tid in ids])
    tagged = []
    for ci, cell in enumerate(cells):
        for pos, item in enumerate(cell):
            tagged.append(((pos + 0.5) / len(cell), ci, pos, item))
    tagged.sort(key=lambda t: (t[0], t[1], t[2]))
    return [t[3] for t in tagged]


def read_rows() -> list[dict]:
    if not OUT.exists():
        return []
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def row_tokens(row: dict) -> int:
    return (row.get("tokens_in", 0) + row.get("tokens_out", 0)
            + (row.get("user_sim_tokens") or 0)
            + (row.get("judge_tokens") or 0))


def classify(err: str | None, ok: bool, stop: str | None,
             config: str = "") -> str | None:
    if ok:
        return None
    text = (err or "").lower()
    # Summarization compaction (deep/summarization configs) slices a tail
    # that can start with an orphan tool message; the endpoint answers
    # 502 for orphan tool messages (probe-verified 2026-12-22, see
    # PROTOCOL-DEVIATIONS-tools.md). That is a framework defect, not
    # provider flakiness.
    if config in ("deep", "summarization") and (
            stop == "infrastructure_error" or "502" in text
            or "overloaded" in text):
        return "F"
    if stop in ("infrastructure_error", "timeout", "user_error"):
        return "P"  # upstream: API disconnect / provider failure
    if any(k in text for k in ("timeout", "timed out", "429", "500", "502",
                               "503", "504", "connection", "rate limit",
                               "overloaded", "api error", "apierror")):
        return "P"
    if text.startswith("checker") or "evaluator" in text:
        return "B"
    if err:
        return "F"
    if stop and "timeout" in stop.lower():
        return "P"
    return "M"  # completed / premature stop, reward < 1: model/config


def write_trace(name: str, payload: dict) -> str:
    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / name
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, default=str)
    return f"traces-tools/{name}"


def update_ledger(run_id: str, stop_reason: str | None = None) -> dict:
    rows = read_rows()
    formal_tokens = sum(row_tokens(r) for r in rows)
    archive = FORMAL / "tools-outage-archive.jsonl"
    archive_tokens = 0
    if archive.exists():
        archive_tokens = sum(row_tokens(json.loads(l)) for l in
                             archive.read_text().splitlines() if l.strip())
    by_cell = collections.Counter(
        f"{r['benchmark']}/{r['domain']}/{r['config']}" for r in rows)
    ledger = {
        "lane": "B-tools",
        "run_id": run_id,
        "token_cap": None,
        "token_cap_note": "lifted by user 2026-12-22; accounting only",
        "prior_pilot_tokens": PILOT_TOKENS,
        "formal_tokens": formal_tokens,
        "outage_archive_tokens": archive_tokens,
        "cumulative_lane_tokens": PILOT_TOKENS + formal_tokens + archive_tokens,
        "agent_tokens": sum(r.get("tokens_in", 0) + r.get("tokens_out", 0)
                            for r in rows),
        "user_sim_tokens": sum(r.get("user_sim_tokens") or 0 for r in rows),
        "judge_tokens": sum(r.get("judge_tokens") or 0 for r in rows),
        "sessions_done": len(rows),
        "sessions_total": 750,
        "nl_unjudged_sessions": sum(
            1 for r in rows if (r.get("subscores") or {}).get("nl_unjudged")),
        "by_cell": dict(sorted(by_cell.items())),
        "wall_s_total": round(sum(r.get("wall_s", 0) for r in rows), 1),
        "stop_reason": stop_reason,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    FORMAL.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
    return ledger


class FormalRunner:
    def __init__(self, bfcl_data_dir: str):
        from loom_session import JsonlWriter
        self.writer = JsonlWriter(OUT)
        self.run_id = f"lane-b-formal-{uuid.uuid4().hex[:8]}"
        self.bfcl_data_dir = bfcl_data_dir
        self._tau2_tasks: dict[str, dict] = {}
        self._tau2_sessions: list = []
        self._tau2_registered: set[str] = set()
        self._bfcl_entries: dict[str, dict] = {}

    # ---- tau2 ------------------------------------------------------------
    def _tau2_setup(self, domain: str) -> dict:
        if domain not in self._tau2_tasks:
            from tau2.runner import get_tasks
            prereg = json.loads((PREREG / "tau2.json").read_text())
            ids = prereg["tasks"][domain]
            self._tau2_tasks[domain] = {
                t.id: t for t in get_tasks(domain, task_split_name="base",
                                           task_ids=ids)}
        return self._tau2_tasks[domain]

    def _patch_nl_judge(self) -> None:
        from tau2.data_model.simulation import RewardInfo
        from tau2.data_model.tasks import RewardType
        from tau2.evaluator.evaluator_nl_assertions import NLAssertionsEvaluator
        if getattr(NLAssertionsEvaluator, "_lane_b_patched", False):
            return
        orig = NLAssertionsEvaluator.calculate_reward.__func__

        def patched(cls, task, full_trajectory):
            ec = task.evaluation_criteria
            if ec is None or not ec.nl_assertions:
                return orig(cls, task, full_trajectory)
            return RewardInfo(
                reward=1.0,  # placeholder, excluded from reported reward
                nl_assertions=[],
                info={"note": "nl_unjudged: hardcoded judge "
                              "gpt-4.1-2025-04-14 unreachable on endpoint"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0})

        NLAssertionsEvaluator.calculate_reward = classmethod(patched)
        NLAssertionsEvaluator._lane_b_patched = True

    def run_tau2(self, item: dict) -> dict:
        import tau2_adapter
        from tau2.data_model.simulation import TextRunConfig
        from tau2.registry import registry
        from tau2.runner.batch import run_tasks as tau2_run_tasks
        self._patch_nl_judge()
        domain, config = item["domain"], item["config"]
        task = self._tau2_setup(domain)[item["task_id"]]
        name = f"loom_formal_{config}"
        if config not in self._tau2_registered:
            registry.register_agent_factory(
                tau2_adapter.create_agent_factory(
                    config, session_sink=self._tau2_sessions), name)
            self._tau2_registered.add(config)
        ec = task.evaluation_criteria
        basis = [str(b).split(".")[-1] for b in (ec.reward_basis if ec else [])]
        nl_unjudged = bool(ec and ec.nl_assertions
                           and "NL_ASSERTION" in basis)
        cfg = TextRunConfig(
            domain=domain, task_ids=[item["task_id"]], agent=name,
            llm_agent="gpt-5.6-sol", llm_user="openai/gpt-5.6-sol",
            llm_args_user={"temperature": 1.0,
                           "api_base": os.environ["LOOM_MODEL_BASE_URL"],
                           "api_key": os.environ["LOOM_MODEL_API_KEY"]},
            num_trials=1, max_concurrency=1, seed=SEED + item["trial"],
            max_retries=0, hallucination_retries=0,
            timeout=1200.0, log_level="WARNING")
        before = len(self._tau2_sessions)
        start = time.monotonic()
        err, sim = None, None
        try:
            results = tau2_run_tasks(cfg, [task], console_display=False)
            sim = results.simulations[0]
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        wall = round(time.monotonic() - start, 3)
        session = self._tau2_sessions[-1] if len(self._tau2_sessions) > before else None
        subscores = {"db": None, "communicate": None, "nl": None,
                     "nl_unjudged": nl_unjudged}
        reward, reward_official, stop = 0.0, None, None
        user_in = user_out = 0
        user_seen = False
        tool_calls = 0
        trace_payload: dict = {"item": item, "err": err}
        if sim is not None:
            stop = str(getattr(sim.termination_reason, "value",
                               sim.termination_reason))
            for m in (sim.messages or []):
                usage = getattr(m, "usage", None)
                if usage and getattr(m, "role", None) == "user":
                    user_seen = True
                    user_in += usage.get("prompt_tokens", 0)
                    user_out += usage.get("completion_tokens", 0)
                if getattr(m, "tool_calls", None):
                    tool_calls += len(m.tool_calls)
            ri = sim.reward_info
            if ri is not None:
                breakdown = {str(k).split(".")[-1]: v for k, v in
                             (ri.reward_breakdown or {}).items()}
                subscores["db"] = breakdown.get("DB")
                if "COMMUNICATE" in breakdown:
                    subscores["communicate"] = breakdown["COMMUNICATE"]
                elif ri.communicate_checks:
                    subscores["communicate"] = (
                        1.0 if all(c.met for c in ri.communicate_checks)
                        else 0.0)
                if not nl_unjudged:
                    subscores["nl"] = breakdown.get("NL_ASSERTION")
                    reward_official = float(ri.reward)
                # reported reward: product of non-NL basis components
                reward = 1.0
                for comp in basis:
                    if comp == "NL_ASSERTION":
                        continue
                    val = breakdown.get(comp)
                    if val is None:
                        reward = 0.0
                        err = err or f"missing basis component {comp}"
                    else:
                        reward *= val
                trace_payload["reward_info"] = ri.model_dump(mode="json")
                trace_payload["reward_breakdown_raw"] = breakdown
            else:
                err = err or f"no reward_info; termination={stop}"
            trace_payload["messages"] = [
                m.model_dump(mode="json") for m in (sim.messages or [])]
            trace_payload["termination_reason"] = stop
        ok = err is None and reward == 1.0
        trace = write_trace(
            f"tau2-{domain}-{config}-{item['task_id']}-t{item['trial']}.json.gz",
            trace_payload)
        return dict(
            run_id=self.run_id, benchmark="tau2", domain=domain,
            config=config, task_id=item["task_id"], trial=item["trial"],
            ok=ok, reward=reward, reward_official=reward_official,
            reward_basis=basis, subscores=subscores,
            tokens_in=session.tokens_in if session else 0,
            tokens_out=session.tokens_out if session else 0,
            user_sim_tokens_in=user_in if user_seen else None,
            user_sim_tokens_out=user_out if user_seen else None,
            user_sim_tokens=(user_in + user_out) if user_seen else None,
            judge_tokens=None,
            wall_s=wall, steps=session.ledger_steps if session else 0,
            tool_calls=tool_calls, stop=stop, err=err,
            failure_class=classify(err, ok, stop, config), trace_file=trace,
            seed=SEED + item["trial"],
            ts=datetime.now(timezone.utc).isoformat())

    # ---- BFCL ------------------------------------------------------------
    def run_bfcl(self, item: dict) -> dict:
        import bfcl_adapter
        domain, config = item["domain"], item["config"]
        if domain not in self._bfcl_entries:
            self._bfcl_entries[domain] = bfcl_adapter.load_entries(
                self.bfcl_data_dir, domain)
        entry = self._bfcl_entries[domain][item["task_id"]]
        sink: list = []
        start = time.monotonic()
        err, reward, usage, verdict = None, 0.0, {}, None
        stop = "completed"
        try:
            usage = asyncio.run(asyncio.wait_for(
                bfcl_adapter.run_entry(entry, config, session_sink=sink),
                timeout=900.0))
        except asyncio.TimeoutError:
            err, stop = "TimeoutError: bfcl session exceeded 900s", "timeout"
        except Exception as exc:
            err, stop = f"{type(exc).__name__}: {exc}", "error"
        if err is None:
            try:
                verdict = bfcl_adapter.score_entry(
                    entry, entry["_ground_truth"], usage["decoded"], domain,
                    f"{self.run_id}-{config}-{item['task_id']}-"
                    f"{uuid.uuid4().hex[:8]}")
                reward = 1.0 if verdict.get("valid") else 0.0
            except Exception as exc:
                err = f"checker {type(exc).__name__}: {exc}"
                stop = "checker_error"
            finally:
                self._clear_bfcl_checker_cache()
        wall = round(time.monotonic() - start, 3)
        session = sink[-1][0] if sink else None
        recorder = sink[-1][1] if sink else []
        decoded = usage.get("decoded")
        ok = err is None and reward == 1.0
        trace = write_trace(
            f"bfcl-{domain}-{config}-{item['task_id']}-t0.json.gz",
            {"item": item, "err": err, "decoded": decoded,
             "recorded_calls": recorder, "verdict": verdict,
             "question_turns": len(entry.get("question", []))})
        return dict(
            run_id=self.run_id, benchmark="bfcl", domain=domain,
            config=config, task_id=item["task_id"], trial=0,
            ok=ok, reward=reward, reward_official=reward,
            reward_basis=["BFCL_STATE_RESPONSE"],
            subscores={"db": None, "communicate": None, "nl": None,
                       "nl_unjudged": False,
                       "bfcl_valid": bool(verdict.get("valid"))
                       if verdict else None},
            tokens_in=usage.get("tokens_in",
                                session.tokens_in if session else 0),
            tokens_out=usage.get("tokens_out",
                                 session.tokens_out if session else 0),
            user_sim_tokens_in=None, user_sim_tokens_out=None,
            user_sim_tokens=None, judge_tokens=None,
            wall_s=wall,
            steps=usage.get("steps",
                            session.ledger_steps if session else 0),
            tool_calls=len(recorder), stop=stop, err=err,
            failure_class=classify(err, ok, stop, config), trace_file=trace,
            seed=SEED, ts=datetime.now(timezone.utc).isoformat())

    @staticmethod
    def _clear_bfcl_checker_cache() -> None:
        # Upstream checker caches backend instances in module globals keyed
        # by unique model_name; clear them so 300 sessions do not leak RAM.
        try:
            from bfcl.eval_checker.multi_turn_eval import multi_turn_utils
            for key in [k for k in vars(multi_turn_utils)
                        if k.endswith("_instance")]:
                del vars(multi_turn_utils)[key]
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve-upstream-execution", action="store_true")
    ap.add_argument("--bfcl-data-dir",
                    default=os.environ.get("BFCL_DATA_DIR", ""))
    ap.add_argument("--max-sessions", type=int, default=0,
                    help="0 = all remaining")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    queue = build_queue()
    done = {(r["benchmark"], r["domain"], r["config"], r["task_id"],
             r["trial"]) for r in read_rows()}
    remaining = [q for q in queue
                 if (q["benchmark"], q["domain"], q["config"], q["task_id"],
                     q["trial"]) not in done]
    print(f"queue={len(queue)} done={len(done)} remaining={len(remaining)}",
          flush=True)
    if args.dry_run:
        print("first 12:", json.dumps(remaining[:12]))
        print("cells:", dict(collections.Counter(
            f"{q['benchmark']}/{q['domain']}/{q['config']}"
            for q in remaining)))
        return 0
    if not args.approve_upstream_execution:
        print("REFUSED: pass --approve-upstream-execution")
        return 2
    if not args.bfcl_data_dir:
        print("REFUSED: --bfcl-data-dir required")
        return 2

    load_model_env()
    runner = FormalRunner(args.bfcl_data_dir)
    update_ledger(runner.run_id)
    ran = 0
    consecutive_err = 0
    for item in remaining:
        if args.max_sessions and ran >= args.max_sessions:
            update_ledger(runner.run_id, "max_sessions_reached")
            print("max_sessions reached", flush=True)
            return 0
        free = shutil.disk_usage("/data/disk").free
        if free < DISK_MIN_FREE:
            update_ledger(runner.run_id,
                          f"disk_guard: free={free} < {DISK_MIN_FREE}")
            print(f"DISK GUARD STOP free={free}", flush=True)
            return 3
        if item["benchmark"] == "tau2":
            row = runner.run_tau2(item)
        else:
            row = runner.run_bfcl(item)
        runner.writer.write(**row)
        ran += 1
        consecutive_err = consecutive_err + 1 if row["err"] else 0
        if consecutive_err >= 6:
            print("OUTAGE GUARD: 6 consecutive error rows, sleeping 600s", flush=True)
            time.sleep(600)
            consecutive_err = 0
        ledger = update_ledger(runner.run_id)
        print(f"[{ledger['sessions_done']}/750] {item['benchmark']} "
              f"{item['domain']} {item['config']} task={item['task_id']} "
              f"trial={item['trial']} ok={row['ok']} reward={row['reward']} "
              f"tok={row_tokens(row)} cum={ledger['cumulative_lane_tokens']} "
              f"wall={row['wall_s']}s err={row['err']}", flush=True)
    update_ledger(runner.run_id, "complete")
    print("COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
