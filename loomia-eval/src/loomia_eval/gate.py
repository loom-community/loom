"""Explicit, fail-closed CI regression gates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .reports import diff_baseline


@dataclass(frozen=True)
class GatePolicy:
    """Required metrics and maximum tolerated degradation per metric."""

    required_metrics: tuple[str, ...] = ()
    tolerances: Mapping[str, float] = field(default_factory=dict)
    directions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for metric, tolerance in self.tolerances.items():
            if tolerance < 0:
                raise ValueError(f"negative tolerance for {metric}")
        for metric, direction in self.directions.items():
            if direction not in {"higher", "lower"}:
                raise ValueError(f"direction for {metric} must be higher or lower")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[dict[str, Any], ...]
    diff: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": list(self.failures), "diff": self.diff}


_DEFAULT_DIRECTIONS = {
    "ppl": "lower",
    "bpb": "lower",
    "multiple_choice_accuracy": "higher",
    "generation_exact_accuracy": "higher",
    "generation_contains_accuracy": "higher",
}


def check_gate(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any] | str | Path,
    policy: GatePolicy,
) -> GateResult:
    """Return a deterministic decision; no baseline or threshold means failure."""
    baseline_report = _load_baseline(baseline)
    diff = diff_baseline(current, baseline_report)
    failures: list[dict[str, Any]] = []
    if not diff["compatible"]:
        failures.append({"code": "incompatible_baseline", "reasons": diff["incompatibilities"]})
    if diff["removed_tasks"]:
        failures.append({"code": "removed_tasks", "tasks": diff["removed_tasks"]})
    if diff["missing_metrics"]:
        failures.append({"code": "missing_metric", "metrics": diff["missing_metrics"]})

    current_metrics = current.get("metrics", {})
    baseline_metrics = baseline_report.get("metrics", {})
    for metric in policy.required_metrics:
        if metric not in policy.tolerances:
            failures.append({"code": "threshold_missing", "metric": metric})
            continue
        if metric not in current_metrics or metric not in baseline_metrics:
            failures.append({"code": "missing_metric", "metric": metric})
            continue
        related = _related_result_metric(metric)
        incomplete = [
            row.get("task_id")
            for row in current.get("results", [])
            if row.get("metric") == related and row.get("status") != "ok"
        ]
        if incomplete:
            failures.append({"code": "incomplete_metric", "metric": metric, "tasks": incomplete})
            continue
        current_value = current_metrics[metric]
        baseline_value = baseline_metrics[metric]
        if not isinstance(current_value, (int, float)) or not isinstance(baseline_value, (int, float)):
            failures.append({"code": "invalid_metric", "metric": metric})
            continue
        direction = policy.directions.get(metric, _DEFAULT_DIRECTIONS.get(metric))
        if direction is None:
            failures.append({"code": "direction_missing", "metric": metric})
            continue
        tolerance = policy.tolerances[metric]
        if direction == "lower":
            regressed = current_value > baseline_value + tolerance
        else:
            regressed = current_value < baseline_value - tolerance
        if regressed:
            failures.append({
                "code": "regression",
                "metric": metric,
                "direction": direction,
                "baseline": baseline_value,
                "current": current_value,
                "tolerance": tolerance,
            })
    return GateResult(passed=not failures, failures=tuple(failures), diff=diff)


def _related_result_metric(metric: str) -> str:
    if metric in {"ppl", "bpb"}:
        return "ppl_bpb"
    if metric == "multiple_choice_accuracy":
        return "multiple_choice"
    if metric.startswith("generation_"):
        return "generation"
    return metric


def _load_baseline(value: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(value, (str, Path)):
        import json

        try:
            return json.loads(Path(value).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load baseline report: {exc}") from exc
    return value
