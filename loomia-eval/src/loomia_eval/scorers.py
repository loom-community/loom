"""Deterministic, literal metric scorers with visible unsupported/error states."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .adapters import EvalAdapter, UnsupportedCapability
from .tasks import Task


@dataclass(frozen=True)
class ScoreResult:
    """One task outcome; failed capabilities are never converted to a score."""

    task_id: str
    metric: str
    status: str
    value: Any = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "task_id": self.task_id,
            "metric": self.metric,
            "status": self.status,
            "value": self.value,
            "details": self.details,
        }
        return result


def score_ppl_bpb(task: Task, adapter: EvalAdapter) -> ScoreResult:
    if "token_logprobs" not in adapter.capabilities:
        return _unsupported(task, "ppl_bpb", "token_logprobs")
    try:
        logprobs = [float(value) for value in adapter.token_logprobs(task.tokens)]
    except UnsupportedCapability:
        return _unsupported(task, "ppl_bpb", "token_logprobs")
    except Exception as exc:  # adapter errors remain explicit task outcomes
        return _error(task, "ppl_bpb", "adapter_error", type(exc).__name__)
    if len(logprobs) != len(task.tokens):
        return _error(task, "ppl_bpb", "length_mismatch", "token/logprob lengths differ")
    if not logprobs:
        return _error(task, "ppl_bpb", "empty_sequence", "PPL has no token denominator")
    if task.byte_count <= 0:
        return _error(task, "ppl_bpb", "invalid_byte_count", "BPB requires positive byte_count")
    if any(not math.isfinite(logprob) for logprob in logprobs):
        return _error(task, "ppl_bpb", "non_finite_logprob", "log-probabilities must be finite")
    nll_nats = -sum(logprobs)
    token_count = len(logprobs)
    return ScoreResult(
        task_id=task.id,
        metric="ppl_bpb",
        status="ok",
        value={
            "ppl": math.exp(nll_nats / token_count),
            "bpb": nll_nats / math.log(2) / task.byte_count,
        },
        details={
            "formula": "ppl=exp(-sum(logprob)/tokens); bpb=-sum(logprob)/(ln(2)*bytes)",
            "token_count": token_count,
            "byte_count": task.byte_count,
            "nll_nats": nll_nats,
            "denominator": {"ppl": "tokens", "bpb": "bytes"},
        },
    )


def score_multiple_choice(task: Task, adapter: EvalAdapter) -> ScoreResult:
    if "choice_loglikelihood" not in adapter.capabilities:
        return _unsupported(task, "multiple_choice", "choice_loglikelihood")
    try:
        scores = [float(adapter.choice_loglikelihood(task.context, choice)) for choice in task.choices]
    except UnsupportedCapability:
        return _unsupported(task, "multiple_choice", "choice_loglikelihood")
    except Exception as exc:
        return _error(task, "multiple_choice", "adapter_error", type(exc).__name__)
    if any(not math.isfinite(score) for score in scores):
        return _error(task, "multiple_choice", "non_finite_score", "choice scores must be finite")
    predicted = max(range(len(scores)), key=lambda index: scores[index])
    return ScoreResult(
        task_id=task.id,
        metric="multiple_choice",
        status="ok",
        value=1.0 if predicted == task.answer else 0.0,
        details={
            "choices": scores,
            "predicted_index": predicted,
            "answer_index": task.answer,
            "normalization": "sum",
            "tie_rule": "lowest index",
        },
    )


def score_generation(task: Task, adapter: EvalAdapter, *, seed: int | None = None) -> ScoreResult:
    if "generation" not in adapter.capabilities:
        return _unsupported(task, "generation", "generation")
    try:
        generated = adapter.generate(task.prompt, max_tokens=task.max_tokens, seed=seed)
    except UnsupportedCapability:
        return _unsupported(task, "generation", "generation")
    except Exception as exc:
        return _error(task, "generation", "adapter_error", type(exc).__name__)
    if not isinstance(generated, str):
        return _error(task, "generation", "invalid_output", "adapter output must be text")
    if task.mode == "exact":
        matched = generated == task.target
    elif task.mode == "contains":
        matched = task.target in generated
    else:  # validated Task objects can be constructed directly; fail explicitly.
        return _error(task, "generation", "invalid_mode", str(task.mode))
    return ScoreResult(
        task_id=task.id,
        metric="generation",
        status="ok",
        value=1.0 if matched else 0.0,
        details={
            "mode": task.mode,
            "target": task.target,
            "generated": generated,
            "seed": seed,
            "normalization": "none",
        },
    )


def score_task(task: Task, adapter: EvalAdapter, *, seed: int | None = None) -> ScoreResult:
    if task.kind == "ppl_bpb":
        return score_ppl_bpb(task, adapter)
    if task.kind == "multiple_choice":
        return score_multiple_choice(task, adapter)
    if task.kind == "generation":
        return score_generation(task, adapter, seed=seed)
    return _error(task, task.kind, "unknown_kind", task.kind)


def score_all(
    tasks: Iterable[Task], adapter: EvalAdapter, *, seed: int | None = None
) -> list[ScoreResult]:
    return [score_task(task, adapter, seed=seed) for task in tasks]


def _unsupported(task: Task, metric: str, capability: str) -> ScoreResult:
    return ScoreResult(
        task_id=task.id,
        metric=metric,
        status="unsupported",
        details={"code": "unsupported_capability", "capability": capability},
    )


def _error(task: Task, metric: str, code: str, message: str) -> ScoreResult:
    return ScoreResult(
        task_id=task.id,
        metric=metric,
        status="error",
        details={"code": code, "message": message},
    )
