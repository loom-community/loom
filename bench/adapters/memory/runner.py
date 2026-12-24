"""Unified runner: 3 baselines + 3 LOOM configs over pre-registered questions.

Configs:
  no-memory      simple_agent, question only
  full-history   simple_agent, whole history stuffed in the user prompt
  raw-retrieval  simple_agent, BM25 top-k sessions stuffed in the prompt
  filesystem     simple_agent + FilesystemMiddleware() (deep's default:
                 VirtualFileSystem); history seeded into .loom/memory.md,
                 injected as a system message on every model call
  summarization  simple_agent + SummarizationMiddleware() defaults
                 (max_messages=20, sha256-placeholder summarizer); history
                 seeded as loop messages, compaction on the question run
  deep           deep_agent() defaults; history seeded as loop messages,
                 filesystem memory left empty (agent never wrote it)

There is no public history/multi-turn input API (Agent.run(prompt: str)),
so message seeding writes agent.loop.messages directly -- the same state
repeated run() calls would have produced, minus per-turn model calls
during ingestion. See README.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from common import BM25, judge, make_model, token_f1  # noqa: E402
from datasets import history_text, load_locomo, load_longmemeval, question_prompt  # noqa: E402

CONFIGS = ["no-memory", "full-history", "raw-retrieval",
           "filesystem", "summarization", "deep"]
TOPK = 5


def seed_messages(agent, item) -> int:
    n = 0
    for s in item["sessions"]:
        for t in s["turns"]:
            agent.loop.messages.append({"role": t["role"], "content": t["content"]})
            n += 1
    return n


async def run_one(model, config: str, item: dict) -> dict:
    from loom import Budget
    from loom.core.loop import CoreJournal
    from loom.harness import deep_agent, simple_agent
    from loom.middleware import FilesystemMiddleware, SummarizationMiddleware

    budget = Budget(steps=8, wall_s=900)
    journal = CoreJournal()
    hist = history_text(item)
    extra: dict = {"history_chars": len(hist), "n_sessions": len(item["sessions"])}
    recall_hit = None

    if config == "no-memory":
        agent = simple_agent(model=model, budget=budget, journal=journal)
        prompt = question_prompt(item, None)
    elif config == "full-history":
        agent = simple_agent(model=model, budget=budget, journal=journal)
        prompt = question_prompt(item, hist)
        recall_hit = 1.0 if item["evidence_sids"] else None
    elif config == "raw-retrieval":
        bm = BM25([s["text"] for s in item["sessions"]])
        idx = sorted(bm.topk(item["question"], k=TOPK))
        retrieved = [item["sessions"][i] for i in idx]
        extra["retrieved_sids"] = [s["sid"] for s in retrieved]
        if item["evidence_sids"]:
            recall_hit = 1.0 if set(item["evidence_sids"]) & {s["sid"] for s in retrieved} else 0.0
        agent = simple_agent(model=model, budget=budget, journal=journal)
        prompt = question_prompt(item, history_text(item, retrieved))
    elif config == "filesystem":
        mw = FilesystemMiddleware()  # virtual FS, exactly deep's no-workspace default
        mw.fs.write(".loom/memory.md", hist)
        agent = simple_agent(model=model, budget=budget, journal=journal, middleware=[mw])
        prompt = question_prompt(item, None)
        recall_hit = 1.0 if item["evidence_sids"] else None
    elif config == "summarization":
        mw = SummarizationMiddleware(journal=journal)  # defaults = deep's parameters
        agent = simple_agent(model=model, budget=budget, journal=journal, middleware=[mw])
        extra["seeded_messages"] = seed_messages(agent, item)
        prompt = question_prompt(item, None)
    elif config == "deep":
        agent = deep_agent(model=model, budget=budget, journal=journal)
        extra["seeded_messages"] = seed_messages(agent, item)
        prompt = question_prompt(item, None)
    else:
        raise ValueError(config)

    t0 = time.time()
    result = await agent.run(prompt)
    wall = time.time() - t0
    extra["compaction_events"] = sum(1 for e in journal.events
                                     if e.get("kind") == "history_compacted")
    extra["steps"] = agent.loop.ledger.steps
    if not hasattr(result, "output") or hasattr(result, "pause_token"):
        return {"output": "", "tokens_in": 0, "tokens_out": 0, "wall_s": wall,
                "recall_hit": recall_hit, "err": "approval_deferred", **extra}
    usage = result.usage
    err = None
    if result.stop_reason is not None:
        err = f"stop:{result.stop_reason.code}"
    tin = usage.input_tokens if usage else 0
    tout = usage.output_tokens if usage else 0
    if result.output and tin == 0:
        err = (err + ";" if err else "") + "usage_missing"
    return {"output": result.output or "", "tokens_in": tin, "tokens_out": tout,
            "wall_s": wall, "recall_hit": recall_hit, "err": err, **extra}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["longmemeval", "locomo"])
    ap.add_argument("--configs", required=True)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token-cap", type=int, default=1_500_000)
    ap.add_argument("--prereg", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2] / "ablation-v3"
    prereg = json.loads(Path(args.prereg or root / "prereg" / f"{args.benchmark}.json").read_text())
    wanted = [q["question_id"] for q in prereg["questions"][args.offset:args.offset + args.limit]]
    items = {q["question_id"]: q for q in
             (load_longmemeval(ids=set(wanted)) if args.benchmark == "longmemeval"
              else load_locomo())}
    configs = args.configs.split(",")
    assert all(c in CONFIGS for c in configs), configs

    model = make_model(stream=False)
    spent = 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        for config in configs:
            for qid in wanted:
                if spent > args.token_cap:
                    print(f"TOKEN CAP hit: spent={spent} cap={args.token_cap}; stopping")
                    return
                item = items[qid]
                try:
                    r = await run_one(model, config, item)
                except Exception as exc:  # provider/framework error -> row, not crash
                    r = {"output": "", "tokens_in": 0, "tokens_out": 0, "wall_s": 0.0,
                         "recall_hit": None, "err": f"{type(exc).__name__}: {exc}"[:300]}
                j = {"ok": False, "raw": "", "tokens_in": 0, "tokens_out": 0}
                if r["output"]:
                    try:
                        j = await judge(model, item["question"], item["answer"],
                                        r["output"], item["abstention"])
                    except Exception as exc:
                        r["err"] = (r["err"] + ";" if r.get("err") else "") + f"judge:{exc}"[:200]
                spent += r["tokens_in"] + r["tokens_out"] + j["tokens_in"] + j["tokens_out"]
                row = {
                    "run_id": args.run_id, "benchmark": args.benchmark, "config": config,
                    "question_id": qid, "qtype": item["qtype"], "ok": bool(j["ok"]),
                    "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                    "wall_s": round(r["wall_s"], 2), "recall_hit": r["recall_hit"],
                    "err": r["err"], "answer_excerpt": r["output"][:300],
                    "gold_excerpt": item["answer"][:200],
                    "judge_tokens_in": j["tokens_in"], "judge_tokens_out": j["tokens_out"],
                    "judge_raw": j["raw"], "model": "gpt-5.6-sol",
                    **{k: v for k, v in r.items()
                       if k not in ("output", "tokens_in", "tokens_out", "wall_s",
                                    "recall_hit", "err")},
                }
                if args.benchmark == "locomo":
                    row["f1"] = round(token_f1(r["output"], item["answer"]), 4)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(config, qid, "ok=", row["ok"], "tin=", row["tokens_in"],
                      "tout=", row["tokens_out"], "wall=", row["wall_s"],
                      "recall=", row["recall_hit"], "err=", row["err"], "spent=", spent,
                      flush=True)
    print("done spent=", spent)


if __name__ == "__main__":
    asyncio.run(main())
