"""Preregistered stratified sample of SWE-bench Verified (30 of 500).

Stage 0 / Lane C. Run BEFORE any generation; the output list is frozen and
must not be swapped after seeing results.

Metadata source (no login required):
  HF datasets-server rows API for princeton-nlp/SWE-bench_Verified
  https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Verified
      &config=default&split=test&offset=<0,100,200,300,400>&length=100
Only instance_id / repo / difficulty are extracted and kept. The gold
`patch`, `test_patch`, `problem_statement` and `hints_text` fields returned
by the API are discarded in memory and never written to disk by this script
(contamination hygiene: the sampler must not become a gold-patch leak).

If the machine running this script has no route to huggingface.co (server1
did not on 2026-12-22: curl returned 000), fetch the same three fields on a
machine that does and pass them in with --meta meta.jsonl (one JSON object
per line with exactly instance_id/repo/difficulty).

Sampling design (seed=20261222):
  - Difficulty quotas are fixed a priori and deliberately oversample hard
    tasks, because the ablation question (does planning / filesystem help?)
    is most sensitive there; a purely proportional draw of 30 would contain
    ~1 task from "1-4 hours" and 0 from ">4 hours".
        <15 min fix: 10   (population 194/500)
        15 min - 1 hour: 13 (population 261/500)
        1-4 hours: 6      (population 42/500)
        >4 hours: 1       (population 3/500)
    Primary analysis is the paired per-task config difference (unweighted)
    plus per-difficulty breakdown; a difficulty-reweighted estimate back to
    the Verified population mix is secondary.
  - Within each difficulty stratum, repo allocation is proportional to the
    stratum's repo counts (largest-remainder, ties broken by repo name).
    Consequence: repos with <~0.5 expected seats (mwaskom/seaborn 2,
    pallets/flask 1, psf/requests 8, pylint-dev/pylint 10) get 0 seats.
  - Within each (difficulty, repo) cell, instances are sorted by
    instance_id, then drawn with random.Random(seed) sequentially in
    difficulty-quota order above and repo-name order inside a stratum.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import subprocess
import sys

SEED = 20261222
DIFFICULTY_QUOTAS = {
    "<15 min fix": 10,
    "15 min - 1 hour": 13,
    "1-4 hours": 6,
    ">4 hours": 1,
}
DATASET = "princeton-nlp/SWE-bench_Verified"
FIELDS = ("instance_id", "repo", "difficulty")


def fetch_metadata() -> list[dict]:
    """Fetch only the three metadata fields via the datasets-server API."""
    rows: list[dict] = []
    for offset in range(0, 500, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            "?dataset=princeton-nlp%2FSWE-bench_Verified"
            f"&config=default&split=test&offset={offset}&length=100"
        )
        out = subprocess.check_output(
            ["curl", "-sS", "--retry", "3", "--max-time", "90", url]
        )
        data = json.loads(out)
        if len(data.get("rows", [])) != 100:
            raise RuntimeError(f"offset {offset}: expected 100 rows")
        for item in data["rows"]:
            row = item["row"]
            rows.append({k: row[k] for k in FIELDS})  # gold fields dropped here
    return rows


def largest_remainder(counter: collections.Counter, n: int) -> dict:
    total = sum(counter.values())
    raw = {k: v * n / total for k, v in counter.items()}
    base = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - base[k]), str(k)))[
        : n - sum(base.values())
    ]:
        base[k] += 1
    return {k: v for k, v in base.items() if v > 0}


def sample(rows: list[dict], seed: int = SEED) -> list[dict]:
    assert len(rows) == 500, len(rows)
    assert len({r["instance_id"] for r in rows}) == 500
    assert set(collections.Counter(r["difficulty"] for r in rows)) == set(
        DIFFICULTY_QUOTAS
    )
    rng = random.Random(seed)
    picked: list[dict] = []
    for difficulty, quota in DIFFICULTY_QUOTAS.items():
        stratum = [r for r in rows if r["difficulty"] == difficulty]
        repo_alloc = largest_remainder(
            collections.Counter(r["repo"] for r in stratum), quota
        )
        for repo in sorted(repo_alloc):
            cell = sorted(
                (r for r in stratum if r["repo"] == repo),
                key=lambda r: r["instance_id"],
            )
            picked.extend(rng.sample(cell, repo_alloc[repo]))
    assert len(picked) == sum(DIFFICULTY_QUOTAS.values()) == 30
    assert len({r["instance_id"] for r in picked}) == 30
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", help="meta.jsonl with instance_id/repo/difficulty")
    ap.add_argument("--out", default="bench/ablation-v3/prereg/swe-bench.json")
    args = ap.parse_args()

    if args.meta:
        rows = [json.loads(line) for line in open(args.meta) if line.strip()]
        source = f"local meta file {args.meta} (fetched via datasets-server API)"
    else:
        rows = fetch_metadata()
        source = "HF datasets-server rows API, princeton-nlp/SWE-bench_Verified"

    picked = sample(rows)
    doc = {
        "benchmark": "swe-bench-verified",
        "seed": SEED,
        "dataset": DATASET,
        "split": "test",
        "universe_size": 500,
        "sample_size": 30,
        "metadata_source": source,
        "metadata_fields_kept": list(FIELDS),
        "gold_fields_discarded": ["patch", "test_patch", "problem_statement",
                                  "hints_text", "FAIL_TO_PASS", "PASS_TO_PASS"],
        "algorithm": (
            "fixed difficulty quotas {<15 min fix:10, 15 min - 1 hour:13, "
            "1-4 hours:6, >4 hours:1} (hard oversampled a priori); within "
            "each difficulty, repo allocation proportional by largest "
            "remainder (ties by repo name); within each (difficulty, repo) "
            "cell sorted by instance_id then random.Random(20261222).sample, "
            "strata processed in quota order, repos in name order"
        ),
        "population_difficulty": dict(
            collections.Counter(r["difficulty"] for r in rows)
        ),
        "population_repo": dict(
            collections.Counter(r["repo"] for r in rows).most_common()
        ),
        "sample_difficulty": dict(
            collections.Counter(r["difficulty"] for r in picked)
        ),
        "sample_repo": dict(collections.Counter(r["repo"] for r in picked).most_common()),
        "configs": ["coding", "coding_minus_planning", "coding_plus_filesystem"],
        "trials_per_task": 1,
        "no_swap_rule": "frozen before generation; no post-hoc replacement",
        "tasks": [
            {
                "instance_id": r["instance_id"],
                "repo": r["repo"],
                "difficulty": r["difficulty"],
            }
            for r in picked
        ],
    }
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {args.out}: {len(picked)} tasks")
    print("difficulty", doc["sample_difficulty"])
    print("repo", doc["sample_repo"])
    for t in doc["tasks"]:
        print(t["instance_id"], t["repo"], t["difficulty"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
