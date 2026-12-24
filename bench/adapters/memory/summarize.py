"""Recompute Lane A formal summary + ledger from memory-results.jsonl.

Usage:
  python3 bench/adapters/memory/summarize.py \
    bench/ablation-v3/formal/memory-results.jsonl \
    [--ledger bench/ablation-v3/formal/ledger-memory.json] [--cap 45000000]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def p95(xs):
    if not xs:
        return None
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(0.95 * len(xs))) - 1))
    return xs[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap", type=int, default=45_000_000)
    args = ap.parse_args()

    rows = []
    for l in Path(args.jsonl).read_text().splitlines():
        if not l.strip():
            continue
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass  # trailing partial line while runner is appending
    groups = defaultdict(list)
    for r in rows:
        groups[(r["benchmark"], r["config"])].append(r)

    total = sum(r.get("total_tokens", 0) for r in rows)
    print(f"rows={len(rows)} total_tokens={total} cap={args.cap} "
          f"pct={100*total/args.cap:.1f}%")
    print(f"{'benchmark':<14} {'config':<18} {'n':>4} {'ok%':>6} {'tok/q':>9} "
          f"{'wall_mean':>9} {'wall_p95':>9} {'compact%':>9} {'recall':>7} {'f1':>6} fails")
    summary = {}
    for (b, c) in sorted(groups):
        g = groups[(b, c)]
        ok = sum(1 for r in g if r["ok"])
        tok = [r.get("total_tokens", 0) for r in g]
        wall = [r["wall_s"] for r in g]
        comp = sum(1 for r in g if r.get("compaction_events", 0) > 0)
        rec = [r["recall_hit"] for r in g if r.get("recall_hit") is not None]
        fails = Counter(r.get("failure_class") for r in g if r.get("failure_class"))
        entry = {
            "n": len(g), "ok": ok, "ok_rate": round(ok / len(g), 4) if g else None,
            "tokens_total": sum(tok),
            "tokens_per_q_mean": round(statistics.mean(tok), 1) if tok else None,
            "agent_tokens_in_mean": round(statistics.mean([r["tokens_in"] for r in g]), 1),
            "summarizer_tokens_mean": round(statistics.mean(
                [r.get("summarizer_tokens_in", 0) + r.get("summarizer_tokens_out", 0)
                 for r in g]), 1),
            "judge_tokens_mean": round(statistics.mean(
                [r["judge_tokens_in"] + r["judge_tokens_out"] for r in g]), 1),
            "wall_mean_s": round(statistics.mean(wall), 2),
            "wall_p95_s": round(p95(wall), 2),
            "compaction_rate": round(comp / len(g), 4),
            "recall_mean": round(statistics.mean(rec), 4) if rec else None,
            "f1_mean": round(statistics.mean([r["f1"] for r in g]), 4),
            "failure_classes": dict(fails),
            "err_rows": sum(1 for r in g if r.get("err")),
        }
        summary[f"{b}/{c}"] = entry
        print(f"{b:<14} {c:<18} {len(g):>4} {100*ok/len(g):>5.1f}% "
              f"{entry['tokens_per_q_mean']:>9.0f} {entry['wall_mean_s']:>9.2f} "
              f"{entry['wall_p95_s']:>9.2f} {100*comp/len(g):>8.1f}% "
              f"{(entry['recall_mean'] if entry['recall_mean'] is not None else float('nan')):>7.3f} "
              f"{entry['f1_mean']:>6.3f} {dict(fails)}")

    if args.ledger:
        ledger = {
            "lane": "A-memory",
            "run_ids": sorted({r["run_id"] for r in rows}),
            "rows": len(rows),
            "total_tokens": total,
            "token_cap_lane": (args.cap if args.cap < 10**9 else None),  # null = cancelled 2026-12-22, accounting only
            "cap_pct": round(100 * total / args.cap, 2),
            "agent_tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
            "judge_tokens": sum(r["judge_tokens_in"] + r["judge_tokens_out"] for r in rows),
            "summarizer_tokens": sum(r.get("summarizer_tokens_in", 0)
                                     + r.get("summarizer_tokens_out", 0) for r in rows),
            "failure_classes": dict(Counter(r.get("failure_class") for r in rows
                                            if r.get("failure_class"))),
            "by_benchmark_config": summary,
            "recompute": ("python3 bench/adapters/memory/summarize.py "
                          "bench/ablation-v3/formal/memory-results.jsonl "
                          "--ledger bench/ablation-v3/formal/ledger-memory.json"),
        }
        Path(args.ledger).write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
        print(f"ledger written: {args.ledger}")


if __name__ == "__main__":
    main()
