"""Validated local JSONL tasks and exact-byte SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_KINDS = {"ppl_bpb", "multiple_choice", "generation"}
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


class TaskSchemaError(ValueError):
    """A task file or record does not satisfy the supported schema."""


class DigestMismatch(ValueError):
    """The exact task bytes do not match the fixed SHA-256 digest."""


@dataclass(frozen=True)
class Task:
    """One validated task; kind-specific fields remain inspectable in ``data``."""

    id: str
    kind: str
    data: Mapping[str, Any]

    @property
    def tokens(self) -> list[int]:
        return list(self.data["tokens"])

    @property
    def byte_count(self) -> int:
        return int(self.data["byte_count"])

    @property
    def context(self) -> str:
        return str(self.data["context"])

    @property
    def choices(self) -> list[str]:
        return list(self.data["choices"])

    @property
    def answer(self) -> int:
        return int(self.data["answer"])

    @property
    def prompt(self) -> str:
        return str(self.data["prompt"])

    @property
    def target(self) -> str:
        return str(self.data["target"])

    @property
    def mode(self) -> str:
        return str(self.data["mode"])

    @property
    def max_tokens(self) -> int:
        return int(self.data["max_tokens"])


@dataclass(frozen=True)
class TaskManifest:
    """Identity of the exact bytes and schema evaluated."""

    sha256: str
    task_count: int
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sha256": self.sha256,
            "task_count": self.task_count,
        }


@dataclass(frozen=True)
class TaskSet:
    """Validated task records and their byte-level manifest."""

    tasks: tuple[Task, ...]
    manifest: TaskManifest

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> TaskSet:
        path = Path(path)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise TaskSchemaError(f"cannot read task file: {exc}") from exc
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or not _HEX64.fullmatch(expected_sha256):
                raise DigestMismatch("expected_sha256 must be 64 hexadecimal characters")
            if digest != expected_sha256.lower():
                raise DigestMismatch(f"task bytes digest {digest} does not match fixed digest")
        records = _parse_jsonl(raw)
        tasks = _validate_records(records)
        return cls(
            tasks=tuple(tasks),
            manifest=TaskManifest(sha256=digest, task_count=len(tasks)),
        )

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> TaskSet:
        """Build a validated set without inventing a file digest.

        This helper is intended for tests and callers that already retain the raw
        bytes separately; reports should normally use :meth:`load`.
        """
        normalized = [dict(record) for record in records]
        tasks = _validate_records(normalized)
        raw = b"".join(
            (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for record in normalized
        )
        return cls(
            tasks=tuple(tasks),
            manifest=TaskManifest(hashlib.sha256(raw).hexdigest(), len(tasks)),
        )


def _parse_jsonl(raw: bytes) -> list[dict[str, Any]]:
    if not raw:
        raise TaskSchemaError("task file is empty")
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(raw.splitlines(), start=1):
        if not raw_line.strip():
            raise TaskSchemaError(f"line {line_number}: blank lines are not allowed")
        try:
            record = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TaskSchemaError(f"line {line_number}: invalid JSON") from exc
        if not isinstance(record, dict):
            raise TaskSchemaError(f"line {line_number}: task must be a JSON object")
        records.append(record)
    if not records:
        raise TaskSchemaError("task file contains no records")
    return records


def _validate_records(records: list[Mapping[str, Any]]) -> list[Task]:
    tasks: list[Task] = []
    seen: set[str] = set()
    for index, original in enumerate(records, start=1):
        record = deepcopy(dict(original))
        prefix = f"record {index}"
        schema_version = record.get("schema_version", SCHEMA_VERSION)
        if schema_version != SCHEMA_VERSION:
            raise TaskSchemaError(f"{prefix}: unsupported schema_version")
        task_id = record.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise TaskSchemaError(f"{prefix}: id must be a non-empty string")
        if task_id in seen:
            raise TaskSchemaError(f"{prefix}: duplicate id {task_id!r}")
        seen.add(task_id)
        kind = record.get("kind")
        if kind not in _KINDS:
            raise TaskSchemaError(f"{prefix}: unknown kind {kind!r}")
        if kind == "ppl_bpb":
            _validate_ppl(record, prefix)
        elif kind == "multiple_choice":
            _validate_multiple_choice(record, prefix)
        else:
            _validate_generation(record, prefix)
        record.pop("id", None)
        record.pop("kind", None)
        record.pop("schema_version", None)
        tasks.append(Task(id=task_id, kind=kind, data=record))
    return tasks


def _validate_ppl(record: Mapping[str, Any], prefix: str) -> None:
    tokens = record.get("tokens")
    if not isinstance(tokens, list) or any(
        isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens
    ):
        raise TaskSchemaError(f"{prefix}: tokens must be a list of non-negative integers")
    byte_count = record.get("byte_count")
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
        raise TaskSchemaError(f"{prefix}: byte_count must be a non-negative integer")


def _validate_multiple_choice(record: Mapping[str, Any], prefix: str) -> None:
    if not isinstance(record.get("context"), str):
        raise TaskSchemaError(f"{prefix}: context must be a string")
    choices = record.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or any(not isinstance(choice, str) for choice in choices)
    ):
        raise TaskSchemaError(f"{prefix}: choices must be a non-empty list of strings")
    answer = record.get("answer")
    if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < len(choices):
        raise TaskSchemaError(f"{prefix}: answer must index choices")
    normalization = record.get("normalization", "sum")
    if normalization != "sum":
        raise TaskSchemaError(f"{prefix}: only sum normalization is supported")


def _validate_generation(record: Mapping[str, Any], prefix: str) -> None:
    for field in ("prompt", "target"):
        if not isinstance(record.get(field), str):
            raise TaskSchemaError(f"{prefix}: {field} must be a string")
    if record.get("mode") not in {"exact", "contains"}:
        raise TaskSchemaError(f"{prefix}: mode must be exact or contains")
    max_tokens = record.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
        raise TaskSchemaError(f"{prefix}: max_tokens must be a non-negative integer")
