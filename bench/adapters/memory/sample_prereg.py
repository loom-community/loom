"""Pre-registered stratified sampling (seed=20261222). Run BEFORE pilot.

LongMemEval: 60 = 6 question types x 10. LoCoMo: 200, categories 1-4,
amortised per conversation (target 20/conv = 5/category/conv, shortfalls
filled from the pooled remainder, category-balanced). File order is
round-robin across strata so 'first N' (pilot) is diverse.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_locomo, longmemeval_index  # noqa: E402

SEED = 20261222
OUT = Path(__file__).resolve().parents[2] / "ablation-v3" / "prereg"


def round_robin(groups: list[list]) -> list:
    out, i = [], 0
    while any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g):
                out.append(g[i])
        i += 1
    return out


def sample_longmemeval() -> dict:
    items = longmemeval_index()
    by_type: dict[str, list] = defaultdict(list)
    for it in items:
        by_type[it["qtype"]].append(it)
    rng = random.Random(SEED)
    picked = {}
    for qtype in sorted(by_type):
        pool = sorted(by_type[qtype], key=lambda x: x["question_id"])
        rng.shuffle(pool)
        picked[qtype] = pool[:10]
    ordered = round_robin([picked[t] for t in sorted(picked)])
    return {
        "benchmark": "longmemeval", "seed": SEED, "n": len(ordered),
        "strata": {t: len(v) for t, v in sorted(picked.items())},
        "pool_sizes": {t: len(v) for t, v in sorted(by_type.items())},
        "order": "round-robin across question types (sorted type name); pilot = first N",
        "questions": [{"question_id": q["question_id"], "type": q["qtype"],
                       "abstention": q["abstention"]} for q in ordered],
    }


def sample_locomo() -> dict:
    items = [q for q in load_locomo() if q["category"] in (1, 2, 3, 4)]
    rng = random.Random(SEED)
    by_conv_cat: dict[tuple, list] = defaultdict(list)
    for q in items:
        by_conv_cat[(q["conv_id"], q["category"])].append(q)
    convs = sorted({q["conv_id"] for q in items})
    picked: dict[str, list] = defaultdict(list)  # conv -> questions
    used: set[str] = set()
    for conv in convs:
        for cat in (1, 2, 3, 4):
            pool = sorted(by_conv_cat[(conv, cat)], key=lambda x: x["qa_index"])
            rng.shuffle(pool)
            for q in pool[:5]:
                picked[conv].append(q)
                used.add(q["question_id"])
    # fill shortfalls to 200 from pooled remainder, category-balanced
    total = sum(len(v) for v in picked.values())
    if total < 200:
        rest = [q for q in items if q["question_id"] not in used]
        rng.shuffle(rest)
        rest.sort(key=lambda q: sum(1 for v in picked.values() for x in v
                                    if x["category"] == q["category"]))
        for q in rest:
            if total >= 200:
                break
            picked[q["conv_id"]].append(q)
            used.add(q["question_id"])
            total += 1
    for ci, c in enumerate(convs):  # interleave categories, rotate per conv
        by_cat = [[q for q in picked[c] if q["category"] == cat] for cat in (1, 2, 3, 4)]
        seq = round_robin(by_cat)
        r = ci % len(seq) if seq else 0
        picked[c] = seq[r:] + seq[:r]
    ordered = round_robin([picked[c] for c in convs])
    cat_counts: dict[str, int] = defaultdict(int)
    for q in ordered:
        cat_counts[f"cat{q['category']}"] += 1
    return {
        "benchmark": "locomo", "seed": SEED, "n": len(ordered),
        "strata": dict(sorted(cat_counts.items())),
        "per_conv": {c: len(picked[c]) for c in convs},
        "pool_size_cat1_4": len(items),
        "order": "round-robin across conversations; pilot = first N",
        "questions": [{"question_id": q["question_id"], "conv_id": q["conv_id"],
                       "qa_index": q["qa_index"], "category": q["category"]}
                      for q in ordered],
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("longmemeval", sample_longmemeval), ("locomo", sample_locomo)]:
        doc = fn()
        (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False))
        print(name, "n=", doc["n"], "strata=", doc["strata"])
