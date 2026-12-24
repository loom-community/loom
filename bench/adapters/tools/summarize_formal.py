"""Recompute Lane B formal summary from tools-results.jsonl (stdlib only).

Usage: python3 bench/adapters/tools/summarize_formal.py \
           [bench/ablation-v3/formal/tools-results.jsonl]
pass^k (tau2): for tasks with >=k trials recorded, fraction whose first k
trials all ok (ok = DB x COMMUNICATE basis reward == 1, NL excluded /
nl_unjudged flagged separately). Also reports per-cell success, tokens,
wall, failure classes, NL-unjudged count.
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1
            else "bench/ablation-v3/formal/tools-results.jsonl")
rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
print(f"rows={len(rows)} file={path}")

cells = collections.defaultdict(list)
for r in rows:
    cells[(r["benchmark"], r["domain"], r["config"])].append(r)
for key in sorted(cells):
    rs = cells[key]
    ok = sum(r["ok"] for r in rs)
    tok = [r["tokens_in"] + r["tokens_out"]
           + (r.get("user_sim_tokens") or 0) for r in rs]
    print(f"{'/'.join(key):45s} n={len(rs):3d} ok={ok:3d} "
          f"rate={ok/len(rs):.3f} tok_mean={statistics.mean(tok):,.0f} "
          f"tok_sum={sum(tok):,} wall_mean={statistics.mean(r['wall_s'] for r in rs):.1f}s")

print("\ntau2 pass^k (tasks with >=k trials; first k trials all ok):")
for domain in ("retail", "airline"):
    for config in ("simple", "planning", "deep"):
        by_task = collections.defaultdict(dict)
        for r in rows:
            if (r["benchmark"], r["domain"], r["config"]) == ("tau2", domain, config):
                by_task[r["task_id"]][r["trial"]] = r["ok"]
        out = []
        for k in (1, 2, 3):
            eligible = [t for t, tr in by_task.items()
                        if all(i in tr for i in range(k))]
            passed = sum(all(tr[i] for i in range(k))
                         for tr in (by_task[t] for t in eligible))
            out.append(f"pass^{k}={passed}/{len(eligible)}"
                       + (f"={passed/len(eligible):.3f}" if eligible else ""))
        print(f"  {domain}/{config}: " + " ".join(out))

agent = sum(r["tokens_in"] + r["tokens_out"] for r in rows)
user = sum(r.get("user_sim_tokens") or 0 for r in rows)
judge = sum(r.get("judge_tokens") or 0 for r in rows)
print(f"\ntokens agent={agent:,} user_sim={user:,} judge={judge:,} "
      f"total={agent+user+judge:,} (+pilot 343,745)")
print(f"wall_s total={sum(r['wall_s'] for r in rows):,.0f}")
print("nl_unjudged sessions:",
      sum(1 for r in rows if (r.get("subscores") or {}).get("nl_unjudged")))
print("failure classes:",
      dict(collections.Counter(r.get("failure_class") for r in rows)))
print("errors:", sum(1 for r in rows if r.get("err")))
dup = [k for k, c in collections.Counter(
    (r["benchmark"], r["domain"], r["config"], r["task_id"], r["trial"])
    for r in rows).items() if c > 1]
print("duplicate keys:", dup)
