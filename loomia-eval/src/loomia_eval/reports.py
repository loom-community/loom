"""Deterministic JSON/Markdown reports and baseline diffs."""

from __future__ import annotations

import json
import platform
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .adapters import EvalAdapter
from .scorers import ScoreResult
from .tasks import TaskSet

REPORT_SCHEMA_VERSION = 1


def build_report(
    task_set: TaskSet,
    adapter: EvalAdapter,
    results: Iterable[ScoreResult],
    *,
    seed: int,
    config: Mapping[str, Any] | None = None,
    timestamp: str | None = None,
    environment: Mapping[str, Any] | None = None,
    baseline: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Build a report from immutable inputs; omit wall-clock time unless supplied."""
    result_list = [result.to_dict() for result in results]
    report: dict[str, Any] = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "task_manifest": task_set.manifest.to_dict(),
        "seed": seed,
        "config": _json_copy(config or {}),
        "adapter": adapter.identity.to_dict(),
        "environment": _json_copy(environment or {"python": platform.python_version()}),
        "results": result_list,
        "metrics": aggregate_metrics(result_list),
        "summary": _summary(result_list),
    }
    if timestamp is not None:
        report["timestamp"] = timestamp
    if baseline is not None:
        report["baseline_diff"] = diff_baseline(report, _load_report(baseline))
    else:
        report["baseline_diff"] = None
    return report


def aggregate_metrics(results: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate only compatible successful outcomes, preserving metric names."""
    rows = list(results)
    metrics: dict[str, float] = {}
    ppl_rows = [row for row in rows if row.get("metric") == "ppl_bpb" and row.get("status") == "ok"]
    if ppl_rows:
        nll = sum(float(row["details"]["nll_nats"]) for row in ppl_rows)
        tokens = sum(int(row["details"]["token_count"]) for row in ppl_rows)
        bytes_ = sum(int(row["details"]["byte_count"]) for row in ppl_rows)
        if tokens > 0 and bytes_ > 0:
            import math

            metrics["ppl"] = math.exp(nll / tokens)
            metrics["bpb"] = nll / math.log(2) / bytes_
    choice_rows = [row for row in rows if row.get("metric") == "multiple_choice" and row.get("status") == "ok"]
    if choice_rows:
        metrics["multiple_choice_accuracy"] = sum(float(row["value"]) for row in choice_rows) / len(choice_rows)
    generation_rows = [row for row in rows if row.get("metric") == "generation" and row.get("status") == "ok"]
    for mode in ("exact", "contains"):
        mode_rows = [row for row in generation_rows if row.get("details", {}).get("mode") == mode]
        if mode_rows:
            metrics[f"generation_{mode}_accuracy"] = sum(float(row["value"]) for row in mode_rows) / len(mode_rows)
    return dict(sorted(metrics.items()))


def diff_baseline(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Compare report identities, task outcomes, and numeric aggregate metrics."""
    current_manifest = current.get("task_manifest", {})
    baseline_manifest = baseline.get("task_manifest", {})
    compatible_reasons: list[str] = []
    if current.get("report_schema_version") != baseline.get("report_schema_version"):
        compatible_reasons.append("report_schema_version")
    if current_manifest.get("schema_version") != baseline_manifest.get("schema_version"):
        compatible_reasons.append("task_schema_version")
    if current_manifest.get("sha256") != baseline_manifest.get("sha256"):
        compatible_reasons.append("task_digest")
    if current.get("config", {}) != baseline.get("config", {}):
        compatible_reasons.append("scorer_config")
    if current.get("adapter", {}) != baseline.get("adapter", {}):
        compatible_reasons.append("adapter_identity")
    current_ids = {row.get("task_id") for row in current.get("results", [])}
    baseline_ids = {row.get("task_id") for row in baseline.get("results", [])}
    current_metrics = current.get("metrics", {})
    baseline_metrics = baseline.get("metrics", {})
    changed: dict[str, dict[str, float]] = {}
    for metric in sorted(current_metrics.keys() & baseline_metrics.keys()):
        current_value, baseline_value = current_metrics[metric], baseline_metrics[metric]
        if isinstance(current_value, (int, float)) and isinstance(baseline_value, (int, float)):
            if current_value != baseline_value:
                changed[metric] = {
                    "current": float(current_value),
                    "baseline": float(baseline_value),
                    "delta": float(current_value - baseline_value),
                }
    return {
        "compatible": not compatible_reasons,
        "incompatibilities": compatible_reasons,
        "added_tasks": sorted(str(item) for item in current_ids - baseline_ids),
        "removed_tasks": sorted(str(item) for item in baseline_ids - current_ids),
        "missing_metrics": sorted(str(item) for item in baseline_metrics.keys() - current_metrics.keys()),
        "added_metrics": sorted(str(item) for item in current_metrics.keys() - baseline_metrics.keys()),
        "changed_metrics": changed,
    }


def render_json(report: Mapping[str, Any]) -> str:
    """Serialize the same report object used by Markdown without nondeterminism."""
    return json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def render_markdown(report: Mapping[str, Any]) -> str:
    manifest = report.get("task_manifest", {})
    adapter = report.get("adapter", {})
    lines = [
        "# loomia-eval report",
        "",
        f"- Task SHA-256: `{manifest.get('sha256', '')}`",
        f"- Tasks: {manifest.get('task_count', 0)}",
        f"- Adapter: `{adapter.get('kind', '')}` / `{adapter.get('name', '')}`",
        f"- Model: `{adapter.get('model', '')}`",
        f"- Seed: `{report.get('seed', '')}`",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(report.get("config", {}), ensure_ascii=False, sort_keys=True, indent=2),
        "```",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for name, value in sorted(report.get("metrics", {}).items()):
        lines.append(f"| {name} | {value:.12g} |" if isinstance(value, float) else f"| {name} | {value} |")
    if not report.get("metrics"):
        lines.append("| (none) | — |")
    lines.extend(["", "## Task outcomes", "", "| Task | Metric | Status | Value |", "|---|---|---|---:|"])
    for row in report.get("results", []):
        value = row.get("value")
        if isinstance(value, dict):
            value = ", ".join(f"{key}={val:.12g}" for key, val in sorted(value.items()))
        lines.append(f"| {row.get('task_id', '')} | {row.get('metric', '')} | {row.get('status', '')} | {value if value is not None else '—'} |")
    baseline = report.get("baseline_diff")
    if baseline is not None:
        lines.extend(["", "## Baseline diff", "", f"- Compatible: `{baseline.get('compatible', False)}`"])
        for key in ("incompatibilities", "added_tasks", "removed_tasks", "missing_metrics"):
            lines.append(f"- {key}: `{json.dumps(baseline.get(key, []), sort_keys=True)}`")
        for metric, change in sorted(baseline.get("changed_metrics", {}).items()):
            lines.append(f"- {metric}: `{change['baseline']:.12g}` → `{change['current']:.12g}`")
    lines.append("")
    return "\n".join(lines)


def write_reports(
    report: Mapping[str, Any], *, json_path: str | Path, markdown_path: str | Path
) -> None:
    Path(json_path).write_text(render_json(report), encoding="utf-8")
    Path(markdown_path).write_text(render_markdown(report), encoding="utf-8")


def _summary(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    rows = list(results)
    summary = {"total": len(rows), "ok": 0, "unsupported": 0, "error": 0}
    for row in rows:
        status = row.get("status")
        if status in summary:
            summary[status] += 1
    return summary


def _load_report(value: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(value, (str, Path)):
        try:
            return json.loads(Path(value).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load baseline report: {exc}") from exc
    return value


_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "credentials",
    "private_key",
    "refresh_token",
    "secret",
    "token",
}


def _json_copy(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        copied = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("config/environment must be JSON-compatible") from exc
    return _redact(copied)


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "<redacted>" if _is_sensitive_key(key) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _is_sensitive_key(key: Any) -> bool:
    normalized = str(key).lower().replace("-", "_")
    return normalized in _SENSITIVE_KEYS or normalized.endswith(("word", "_token", "_key", "_secret"))
