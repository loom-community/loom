"""Deterministic pre-registration sampling for Lane B (tools).

Run BEFORE any pilot. Stdlib only; no upstream code is imported or executed.
Task-ID universes are the documented ID spaces, verified by reading upstream
data files / dataset documentation (see README.md in this directory):

- tau2 retail:  ids "0".."113"  (114 base tasks in tau2 v1.0.1 / current
  main split_tasks.json; the original tau-bench paper had 115, one task was
  removed in tau2 fixes -- the brief's "115" is stale, see LANE-B-REPORT.md)
- tau2 airline: ids "0".."49"   (50 tasks)
- BFCL v3 multi_turn_base:         multi_turn_base_0..199
- BFCL v3 multi_turn_long_context: multi_turn_long_context_0..199

Sampling algorithm (exact, reproducible):
  rng = random.Random(SEED); for each domain in listed order:
  selected = sorted(rng.sample(universe, n), key=universe.index)
One RNG stream per benchmark file, domains sampled sequentially.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20261222

TAU2_UNIVERSE = {
    "retail": [str(i) for i in range(114)],
    "airline": [str(i) for i in range(50)],
}
TAU2_N = {"retail": 30, "airline": 20}

BFCL_UNIVERSE = {
    "multi_turn_base": [f"multi_turn_base_{i}" for i in range(200)],
    "multi_turn_long_context": [f"multi_turn_long_context_{i}" for i in range(200)],
}
BFCL_N = {"multi_turn_base": 50, "multi_turn_long_context": 50}


def sample(universe: dict[str, list[str]], counts: dict[str, int], seed: int = SEED):
    rng = random.Random(seed)
    out = {}
    for domain, ids in universe.items():
        picked = rng.sample(ids, counts[domain])
        out[domain] = sorted(picked, key=ids.index)
    return out


def build() -> tuple[dict, dict]:
    tau2 = {
        "benchmark": "tau2",
        "seed": SEED,
        "upstream": "sierra-research/tau2-bench",
        "upstream_pin_recommended": "v1.0.1 (fc0055dc4e0a316c3f83133267fbd6faaa770992)",
        "universe_sizes": {k: len(v) for k, v in TAU2_UNIVERSE.items()},
        "sample_sizes": TAU2_N,
        "algorithm": "random.Random(seed); sequential rng.sample per domain in order retail,airline; selected sorted by universe order",
        "tasks": sample(TAU2_UNIVERSE, TAU2_N),
        "configs": ["simple", "planning", "deep"],
        "trials_per_task": 3,
        "agent_model": "gpt-5.6-sol (sub2api)",
        "user_sim_model": "gpt-5.6-sol (sub2api, same endpoint)",
        "nl_judge_model": "upstream-hardcoded in v1.0.1: gpt-4.1-2025-04-14; if endpoint cannot serve it, repoint to gpt-5.6-sol and record deviation (scores then not leaderboard-comparable)",
    }
    bfcl = {
        "benchmark": "bfcl_v3_multi_turn",
        "seed": SEED,
        "upstream": "ShishirPatil/gorilla berkeley-function-call-leaderboard (bfcl-eval)",
        "upstream_pin_recommended": "pin exact bfcl-eval version/commit at install time and record here before formal run; v3 data files BFCL_v3_multi_turn_*.json (current main ships v4 files)",
        "universe_sizes": {k: len(v) for k, v in BFCL_UNIVERSE.items()},
        "sample_sizes": BFCL_N,
        "algorithm": "random.Random(seed); sequential rng.sample per domain in order multi_turn_base,multi_turn_long_context; selected sorted by universe order",
        "tasks": sample(BFCL_UNIVERSE, BFCL_N),
        "configs": ["simple", "planning", "summarization"],
        "trials_per_task": 1,
        "agent_model": "gpt-5.6-sol (sub2api)",
        "user_sim_model": None,
        "judge_model": None,
    }
    return tau2, bfcl


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "ablation-v3" / "prereg"
    root.mkdir(parents=True, exist_ok=True)
    tau2, bfcl = build()
    (root / "tau2.json").write_text(json.dumps(tau2, indent=2, ensure_ascii=False) + "\n")
    (root / "bfcl.json").write_text(json.dumps(bfcl, indent=2, ensure_ascii=False) + "\n")
    print("tau2 retail", tau2["tasks"]["retail"])
    print("tau2 airline", tau2["tasks"]["airline"])
    print("bfcl base", bfcl["tasks"]["multi_turn_base"])
    print("bfcl long", bfcl["tasks"]["multi_turn_long_context"])
