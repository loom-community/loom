"""Offline, deterministic scoring helpers + mutation checks (Lane B).

These do NOT replace the official evaluators (tau2 evaluator / BFCL
multi_turn_checker), which must be used for any reported reward. They exist
so the adapter's own bookkeeping (final-state comparison, decoded-call
formatting, pass^k) can be smoke- and mutation-tested offline with no
upstream code executed and no model calls: a constructed wrong end-state /
wrong answer must score fail, the correct one must score pass.
"""
from __future__ import annotations

import copy
import math
from typing import Any


def canonical(value: Any) -> Any:
    """Order-insensitive canonical form for DB/backend state comparison."""
    if isinstance(value, dict):
        return {k: canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def state_equal(predicted: Any, gold: Any) -> bool:
    return canonical(predicted) == canonical(gold)


def db_reward(predicted_db: Any, gold_db: Any,
              communicate_ok: bool = True, nl_ok: bool = True) -> float:
    """tau2-style multiplicative reward over the components in reward_basis."""
    reward = 1.0 if state_equal(predicted_db, gold_db) else 0.0
    if not communicate_ok:
        reward *= 0.0
    if not nl_ok:
        reward *= 0.0
    return reward


def bfcl_turn_ok(model_state: Any, gold_state: Any,
                 model_responses: list, gold_responses: list) -> bool:
    """BFCL multi-turn per-turn check shape: state AND response must match."""
    return state_equal(model_state, gold_state) and \
        canonical(model_responses) == canonical(gold_responses)


def pass_hat_k(n_trials: int, n_success: int, k: int) -> float:
    if k > n_trials:
        raise ValueError("k must be <= n_trials")
    if n_success < k:
        return 0.0
    return math.comb(n_success, k) / math.comb(n_trials, k)


def format_call(name: str, args: dict) -> str:
    """BFCL decoded-call string, e.g. cd(folder='document')."""
    inner = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{name}({inner})"


def mutation_checks() -> list[tuple[str, bool]]:
    """Each check must be True; wrong-state/wrong-answer cases must fail."""
    gold_db = {"orders": {"#W1": {"status": "cancelled", "total": 42}},
               "users": {"u1": {"name": "Lin"}}}
    same = copy.deepcopy(gold_db)
    wrong_status = copy.deepcopy(gold_db)
    wrong_status["orders"]["#W1"]["status"] = "pending"
    extra_write = copy.deepcopy(gold_db)
    extra_write["orders"]["#W2"] = {"status": "cancelled", "total": 1}
    missing = {"users": {"u1": {"name": "Lin"}}}
    return [
        ("correct end-state passes", db_reward(same, gold_db) == 1.0),
        ("wrong end-state fails (mutation)", db_reward(wrong_status, gold_db) == 0.0),
        ("extra write fails (mutation)", db_reward(extra_write, gold_db) == 0.0),
        ("missing write fails (mutation)", db_reward(missing, gold_db) == 0.0),
        ("communicate miss fails", db_reward(same, gold_db, communicate_ok=False) == 0.0),
        ("nl miss fails", db_reward(same, gold_db, nl_ok=False) == 0.0),
        ("bfcl correct turn passes",
         bfcl_turn_ok({"cwd": "/temp"}, {"cwd": "/temp"}, ["ok"], ["ok"])),
        ("bfcl wrong state fails (mutation)",
         not bfcl_turn_ok({"cwd": "/"}, {"cwd": "/temp"}, ["ok"], ["ok"])),
        ("bfcl wrong response fails (mutation)",
         not bfcl_turn_ok({"cwd": "/temp"}, {"cwd": "/temp"}, ["err"], ["ok"])),
        ("pass^3 all-pass", pass_hat_k(3, 3, 3) == 1.0),
        ("pass^3 two-of-three", pass_hat_k(3, 2, 3) == 0.0),
        ("pass^2 two-of-three", abs(pass_hat_k(3, 2, 2) - 1 / 3) < 1e-9),
        ("format_call", format_call("cd", {"folder": "document"}) == "cd(folder='document')"),
    ]


if __name__ == "__main__":
    failed = [name for name, ok in mutation_checks() if not ok]
    for name, ok in mutation_checks():
        print(("PASS" if ok else "FAIL"), name)
    raise SystemExit(1 if failed else 0)
