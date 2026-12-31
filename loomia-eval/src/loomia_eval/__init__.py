"""Local-only, deterministic evaluation contracts for loomia."""

from .adapters import (
    AdapterError,
    AdapterIdentity,
    EvalAdapter,
    LocalCheckpointAdapter,
    NetworkDisabled,
    OpenAICompatibleAdapter,
    UnsupportedCapability,
)
from .gate import GatePolicy, GateResult, check_gate
from .reports import (
    aggregate_metrics,
    build_report,
    diff_baseline,
    render_json,
    render_markdown,
    write_reports,
)
from .scorers import (
    ScoreResult,
    score_all,
    score_generation,
    score_multiple_choice,
    score_ppl_bpb,
    score_task,
)
from .tasks import DigestMismatch, Task, TaskManifest, TaskSchemaError, TaskSet

__all__ = [
    "AdapterError",
    "AdapterIdentity",
    "DigestMismatch",
    "EvalAdapter",
    "GatePolicy",
    "GateResult",
    "LocalCheckpointAdapter",
    "NetworkDisabled",
    "OpenAICompatibleAdapter",
    "ScoreResult",
    "Task",
    "TaskManifest",
    "TaskSchemaError",
    "TaskSet",
    "UnsupportedCapability",
    "aggregate_metrics",
    "build_report",
    "check_gate",
    "diff_baseline",
    "render_json",
    "render_markdown",
    "score_all",
    "score_generation",
    "score_multiple_choice",
    "score_ppl_bpb",
    "score_task",
    "write_reports",
]
