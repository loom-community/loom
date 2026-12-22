"""Formal runner for ablation v3 Lane A (memory).

Extends runner.py (Stage 0 pilot) with:
- summarization-llm config: SummarizationMiddleware(summarizer=<LLM callable>)
  using the same gpt-5.6-sol model; summarizer tokens recorded separately.
  The shipped-default hash summarizer remains available as `summarization`
  and inside `deep` (deep_agent defaults). See
  bench/ablation-v3/formal/PROTOCOL-DEVIATIONS.md (memory chapter).
- resume: rows already in --out with same run_id+benchmark+config+question_id
  are skipped (never re-run, never duplicated).
- cumulative token cap over the whole --out file (agent+judge+summarizer),
  checked before every row; disk-free check before every config block.
- per-row fields: trial, stop, failure_class (F/M/B/P), compaction_events,
  steps, tool_calls (+names), summarizer/judge token split, f1, recall_hit.
- slim gzip traces under --traces-dir (journal events with long strings
  truncated + sha256/len, approval tokens scrubbed; dataset history is
  never copied into traces).
- 429 / rate-limit from provider: hard stop, row NOT written (resume-safe).
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from common import BM25, judge, make_model, token_f1  # noqa: E402
from datasets import history_text, load_locomo, load_longmemeval, question_prompt  # noqa: E402

CONFIGS = ["no-memory", "full-history", "raw-retrieval", "filesystem",
           "summarization", "summarization-llm", "deep"]
TOPK = 5
DISK_MIN_FREE = 1_500_000_000

SUMMARIZER_SYSTEM = (
    "You compress a long chat history into a faithful memory summary. "
    "Preserve every concrete fact: names, dates, numbers, preferences, "
    "plans, and especially later updates that override earlier facts "
    "(state both the old and the new value with their dates). "
    "Do not invent anything. Be thorough but concise; use compact "
    "bullet-like lines grouped by topic/person. Output only the summary."
)


class RateLimitStop(Exception):
    pass


def _is_rate_limit(exc: Exception) -> bool:
    s = f"{type(exc).__name__}: {exc}".lower()
    return "429" in s or "rate limit" in s or "rate_limit" in s or "too many requests" in s


def seed_messages(agent, item) -> int:
    n = 0
    for s in item["sessions"]:
        for t in s["turns"]:
            agent.loop.messages.append({"role": t["role"], "content": t["content"]})
            n += 1
    return n


def make_llm_summarizer(model, stats: dict):
    async def summarizer(middle):
        from loom.core.model import ModelRequest

        transcript = "\n".join(
            f"{m.get('role', '?')}: {m.get('content', '')}" for m in middle
        )
        req = ModelRequest(
            [
                {"role": "system", "content": SUMMARIZER_SYSTEM},
                {"role": "user", "content": f"Chat history to compress:\n\n{transcript}\n\nSummary:"},
            ],
            [],
        )
        text = ""
        async for event in model.complete(req):
            if event.kind == "text" and event.text:
                text += event.text
            stats["tokens_in"] += event.input_tokens or 0
            stats["tokens_out"] += event.output_tokens or 0
        stats["calls"] += 1
        stats["summary_chars"] += len(text)
        if not text.strip():
            raise RuntimeError("llm summarizer returned empty summary")
        return "[loom:summary llm] " + text.strip()

    return summarizer


def tool_call_names(agent) -> list[str]:
    names = []
    for m in agent.loop.messages:
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name")
            if fn:
                names.append(fn)
    return names


async def run_one(model, config: str, item: dict) -> dict:
    from loom import Budget
    from loom.core.loop import CoreJournal
    from loom.harness import deep_agent, simple_agent
    from loom.middleware import FilesystemMiddleware, SummarizationMiddleware

    budget = Budget(steps=8, wall_s=900)
    journal = CoreJournal()
    hist = history_text(item)
    summ_stats = {"tokens_in": 0, "tokens_out": 0, "calls": 0, "summary_chars": 0}
    extra: dict = {"history_chars": len(hist), "n_sessions": len(item["sessions"]),
                   "seeded_messages": 0}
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
        mw = FilesystemMiddleware()  # virtual FS = deep's no-workspace default
        mw.fs.write(".loom/memory.md", hist)
        agent = simple_agent(model=model, budget=budget, journal=journal, middleware=[mw])
        prompt = question_prompt(item, None)
        recall_hit = 1.0 if item["evidence_sids"] else None
    elif config in ("summarization", "summarization-llm"):
        summarizer = make_llm_summarizer(model, summ_stats) if config == "summarization-llm" else None
        mw = SummarizationMiddleware(journal=journal, summarizer=summarizer)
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
    try:
        result = await agent.run(prompt)
    except Exception as exc:
        if _is_rate_limit(exc):
            raise RateLimitStop(str(exc)[:300]) from exc
        raise
    wall = time.time() - t0
    extra["compaction_events"] = sum(1 for e in journal.events
                                     if e.get("kind") == "history_compacted")
    extra["summarization_failed"] = sum(1 for e in journal.events
                                        if e.get("kind") == "summarization_failed")
    extra["steps"] = agent.loop.ledger.steps
    names = tool_call_names(agent)
    extra["tool_calls"] = len(names)
    extra["tool_call_names"] = names
    extra["summarizer_tokens_in"] = summ_stats["tokens_in"]
    extra["summarizer_tokens_out"] = summ_stats["tokens_out"]
    extra["summarizer_calls"] = summ_stats["calls"]
    extra["summary_chars"] = summ_stats["summary_chars"]
    extra["_journal"] = journal.events
    if not hasattr(result, "output") or hasattr(result, "pause_token"):
        return {"output": "", "tokens_in": 0, "tokens_out": 0, "wall_s": wall,
                "recall_hit": recall_hit, "err": "approval_deferred",
                "stop": "approval_deferred", **extra}
    usage = result.usage
    stop = result.stop_reason.code if result.stop_reason is not None else None
    err = f"stop:{stop}" if stop else None
    tin = usage.input_tokens if usage else 0
    tout = usage.output_tokens if usage else 0
    if result.output and tin == 0:
        err = (err + ";" if err else "") + "usage_missing"
    return {"output": result.output or "", "tokens_in": tin, "tokens_out": tout,
            "wall_s": wall, "recall_hit": recall_hit, "err": err, "stop": stop, **extra}


def classify(row: dict) -> str | None:
    """F framework / M model / B measurement / P provider; None when ok."""
    err = row.get("err") or ""
    if row.get("summarization_failed"):
        return "F"
    if err:
        if err.startswith("provider:"):
            return "P"
        if "judge:" in err or "usage_missing" in err:
            return "B"
        return "F"  # approval_deferred, stop:*, framework exceptions
    if row["config"] in ("summarization", "summarization-llm", "deep") \
            and row.get("seeded_messages", 0) > 20 and not row.get("compaction_events"):
        return "F"  # compaction expected but never fired
    if not row["ok"]:
        return "M"
    return None


def _slim(obj, depth=0):
    if isinstance(obj, str):
        if len(obj) > 2000:
            return {"_truncated": True, "len": len(obj),
                    "sha256": hashlib.sha256(obj.encode()).hexdigest(),
                    "head": obj[:1000], "tail": obj[-500:]}
        return obj
    if isinstance(obj, dict):
        return {k: _slim(v, depth + 1) for k, v in obj.items()
                if k not in ("token", "secret", "pause_token")}
    if isinstance(obj, (list, tuple)):
        return [_slim(v, depth + 1) for v in obj[:200]]
    return obj


def write_trace(traces_dir: Path, row: dict, journal_events, answer: str) -> str:
    traces_dir.mkdir(parents=True, exist_ok=True)
    name = f"{row['benchmark']}__{row['config']}__{row['question_id'].replace('#', '_')}.json.gz"
    payload = {"row": {k: v for k, v in row.items() if k != "trace"},
               "answer": answer[:4000],
               "journal": _slim(journal_events or [])}
    with gzip.open(traces_dir / name, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return name


def load_existing(out: Path, run_id: str):
    done, spent = set(), 0
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            spent += (r.get("tokens_in", 0) + r.get("tokens_out", 0)
                      + r.get("judge_tokens_in", 0) + r.get("judge_tokens_out", 0)
                      + r.get("summarizer_tokens_in", 0) + r.get("summarizer_tokens_out", 0))
            if r.get("run_id") == run_id:
                done.add((r["benchmark"], r["config"], r["question_id"]))
    return done, spent


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", required=True, help="comma list: longmemeval,locomo")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--limit", type=int, default=None, help="per benchmark, prereg order")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traces-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token-cap", type=int, default=45_000_000,
                    help="cumulative lane cap over whole --out file")
    args = ap.parse_args()

    benchmarks = args.benchmarks.split(",")
    configs = args.configs.split(",")
    assert all(c in CONFIGS for c in configs), configs
    root = Path(__file__).resolve().parents[2] / "ablation-v3"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    traces_dir = Path(args.traces_dir)
    done, spent = load_existing(out, args.run_id)
    print(f"resume: {len(done)} rows done for {args.run_id}, spent={spent} cap={args.token_cap}",
          flush=True)

    # Load datasets once (LoCoMo items share session lists per conversation).
    prereg, items = {}, {}
    for b in benchmarks:
        prereg[b] = json.loads((root / "prereg" / f"{b}.json").read_text())
        wanted_all = [q["question_id"] for q in prereg[b]["questions"]]
        if b == "longmemeval":
            items[b] = {q["question_id"]: q for q in load_longmemeval(ids=set(wanted_all))}
        else:
            items[b] = {q["question_id"]: q for q in load_locomo()
                        if q["question_id"] in set(wanted_all)}
        missing = [q for q in wanted_all if q not in items[b]]
        assert not missing, (b, missing[:5])

    model = make_model(stream=False)
    consec_provider_err = 0
    with out.open("a") as fh:
        for config in configs:
            free = shutil.disk_usage("/data/disk").free
            print(f"config {config}: disk free={free/1e9:.2f}GB spent={spent}", flush=True)
            if free < DISK_MIN_FREE:
                print("DISK STOP: free < 1.5GB; stopping before config", config, flush=True)
                return
            for b in benchmarks:
                qs = prereg[b]["questions"][args.offset:]
                if args.limit is not None:
                    qs = qs[:args.limit]
                for q in qs:
                    qid = q["question_id"]
                    if (b, config, qid) in done:
                        continue
                    if spent >= args.token_cap:
                        print(f"TOKEN CAP hit: spent={spent} cap={args.token_cap}; stopping",
                              flush=True)
                        return
                    item = items[b][qid]
                    journal_events = []
                    try:
                        r = await run_one(model, config, item)
                        journal_events = r.pop("_journal", [])
                    except RateLimitStop as exc:
                        print(f"RATE LIMIT hard stop (row not written): {exc}", flush=True)
                        return
                    except Exception as exc:  # provider/framework error -> row, not crash
                        if _is_rate_limit(exc):
                            print(f"RATE LIMIT hard stop (row not written): {exc}", flush=True)
                            return
                        r = {"output": "", "tokens_in": 0, "tokens_out": 0, "wall_s": 0.0,
                             "recall_hit": None, "stop": None,
                             "err": f"provider:{type(exc).__name__}: {exc}"[:300],
                             "history_chars": 0, "n_sessions": len(item["sessions"]),
                             "seeded_messages": 0, "compaction_events": 0,
                             "summarization_failed": 0, "steps": 0, "tool_calls": 0,
                             "tool_call_names": [], "summarizer_tokens_in": 0,
                             "summarizer_tokens_out": 0, "summarizer_calls": 0,
                             "summary_chars": 0}
                    j = {"ok": False, "raw": "", "tokens_in": 0, "tokens_out": 0}
                    judged = False
                    if r["output"]:
                        try:
                            j = await judge(model, item["question"], item["answer"],
                                            r["output"], item["abstention"])
                            judged = True
                        except Exception as exc:
                            if _is_rate_limit(exc):
                                print(f"RATE LIMIT hard stop at judge (row not written): {exc}",
                                      flush=True)
                                return
                            r["err"] = (r["err"] + ";" if r.get("err") else "") + f"judge:{exc}"[:200]
                    row = {
                        "run_id": args.run_id, "benchmark": b, "config": config,
                        "question_id": qid, "trial": 1, "qtype": item["qtype"],
                        "ok": bool(j["ok"]), "judged": judged,
                        "f1": round(token_f1(r["output"], item["answer"]), 4),
                        "recall_hit": r["recall_hit"],
                        "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                        "judge_tokens_in": j["tokens_in"], "judge_tokens_out": j["tokens_out"],
                        "summarizer_tokens_in": r.get("summarizer_tokens_in", 0),
                        "summarizer_tokens_out": r.get("summarizer_tokens_out", 0),
                        "wall_s": round(r["wall_s"], 2),
                        "steps": r.get("steps", 0), "tool_calls": r.get("tool_calls", 0),
                        "tool_call_names": r.get("tool_call_names", []),
                        "compaction_events": r.get("compaction_events", 0),
                        "summarization_failed": r.get("summarization_failed", 0),
                        "seeded_messages": r.get("seeded_messages", 0),
                        "stop": r.get("stop"), "err": r["err"],
                        "answer_excerpt": r["output"][:300],
                        "gold_excerpt": item["answer"][:200],
                        "judge_raw": j["raw"], "model": "gpt-5.6-sol",
                        "history_chars": r.get("history_chars", 0),
                        "n_sessions": r.get("n_sessions", 0),
                        "summarizer_calls": r.get("summarizer_calls", 0),
                        "summary_chars": r.get("summary_chars", 0),
                        "ts": int(time.time()),
                    }
                    if "retrieved_sids" in r:
                        row["retrieved_sids"] = r["retrieved_sids"]
                    row["total_tokens"] = (row["tokens_in"] + row["tokens_out"]
                                           + row["judge_tokens_in"] + row["judge_tokens_out"]
                                           + row["summarizer_tokens_in"]
                                           + row["summarizer_tokens_out"])
                    row["failure_class"] = classify(row)
                    if row["failure_class"] == "P":
                        consec_provider_err += 1
                        if consec_provider_err >= 5:
                            print(f"PROVIDER OUTAGE hard stop after {consec_provider_err} "
                                  f"consecutive provider errors (row not written): {row['err']}",
                                  flush=True)
                            return
                    else:
                        consec_provider_err = 0
                    row["trace"] = write_trace(traces_dir, row, journal_events, r["output"])
                    spent += row["total_tokens"]
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done.add((b, config, qid))
                    print(b, config, qid, "ok=", row["ok"], "tin=", row["tokens_in"],
                          "summ_tin=", row["summarizer_tokens_in"],
                          "wall=", row["wall_s"], "compact=", row["compaction_events"],
                          "tools=", row["tool_call_names"], "err=", row["err"],
                          "spent=", spent, flush=True)
    print("done spent=", spent, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
