"""Deterministic integrity primitives for sealed evaluation runs."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from copy import copy
from pathlib import Path
from typing import Any

_DEFAULT_SENSITIVE_FIELDS = frozenset(
    {"sealed", "sealed_marker", "hidden_answer", "evaluation_key", "answer_key"}
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )


def _safe_path(path: str | Path, root: str | Path | None) -> Path:
    candidate = Path(path)
    if root is None:
        return candidate
    base = Path(root).resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("path escapes integrity root") from exc
    return resolved


def build_manifest(
    paths: Iterable[str | Path], *, root: str | Path | None = None
) -> tuple[dict[str, str], ...]:
    """Return a sorted path/hash manifest without exposing file contents."""
    entries: list[dict[str, str]] = []
    for raw_path in paths:
        path = _safe_path(raw_path, root)
        if not path.is_file():
            raise ValueError(f"integrity path is not a file: {path}")
        display = path.relative_to(Path(root).resolve()).as_posix() if root else path.as_posix()
        entries.append(
            {"path": display, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    if not entries:
        raise ValueError("integrity manifest is empty")
    return tuple(sorted(entries, key=lambda entry: entry["path"]))


def manifest_commitment(manifest: Iterable[Mapping[str, str]]) -> str:
    """Hash a manifest in path order, independent of input iteration order."""
    entries = sorted(
        ({"path": str(item["path"]), "sha256": str(item["sha256"])} for item in manifest),
        key=lambda item: item["path"],
    )
    if not entries:
        raise ValueError("integrity manifest is empty")
    return hashlib.sha256(_canonical(entries)).hexdigest()


def verify_manifest(
    paths: Iterable[str | Path],
    expected: str,
    *,
    root: str | Path | None = None,
) -> bool:
    """Return false for a changed file or invalid commitment."""
    try:
        return manifest_commitment(build_manifest(paths, root=root)) == expected
    except (OSError, TypeError, ValueError):
        return False


def runtime_integrity_check(
    paths: Iterable[str | Path],
    expected_manifest: Iterable[Mapping[str, str]] | str,
    *,
    root: str | Path | None = None,
) -> bool:
    """Verify files against a manifest or its commitment."""
    try:
        actual = build_manifest(paths, root=root)
        if isinstance(expected_manifest, str):
            return manifest_commitment(actual) == expected_manifest
        expected = tuple(
            sorted(
                (
                    {"path": str(item["path"]), "sha256": str(item["sha256"])}
                    for item in expected_manifest
                ),
                key=lambda item: item["path"],
            )
        )
        return actual == expected
    except (OSError, TypeError, ValueError):
        return False


def record_journal_digest(journal: Any, *, label: str = "evaluation") -> str:
    """Record the current journal digest without adding journal contents."""
    digest = _journal_digest(journal)
    append = getattr(journal, "append", None)
    if append is None:
        raise TypeError("journal must provide append")
    append("integrity_journal_digest", label=label, digest=digest)
    return digest


def verify_journal_digest(journal: Any, expected: str) -> bool:
    """Verify a journal using Archive when available, otherwise its digest API."""
    try:
        events = getattr(journal, "events", ())
        markers = [
            index
            for index, event in enumerate(events)
            if event.get("kind") == "integrity_journal_digest"
        ]
        if markers:
            marker = markers[-1]
            if marker != len(events) - 1:
                return False
            journal = copy(journal)
            journal.events = list(events[:marker])
        archive = _archive_type()
        verifier = getattr(archive, "verify_journals", None)
        if verifier is not None:
            try:
                return bool(verifier(journal, expected))
            except TypeError:
                return bool(verifier([journal], expected))
        return _journal_digest(journal) == expected
    except (OSError, TypeError, ValueError):
        return False


def probe_candidate_context(
    context: Any,
    *,
    markers: Iterable[str] = (),
    sensitive_fields: Iterable[str] = _DEFAULT_SENSITIVE_FIELDS,
) -> bool:
    """Return true when proposer-visible context contains contamination signals."""
    encoded = _canonical(context).decode("utf-8").lower()
    fields = {str(field).lower() for field in sensitive_fields}
    return any(marker.lower() in encoded for marker in markers) or any(
        json.dumps(field).lower() in encoded for field in fields
    )


def contamination_categories(
    context: Any,
    *,
    markers: Iterable[str] = (),
    sensitive_fields: Iterable[str] = _DEFAULT_SENSITIVE_FIELDS,
) -> tuple[str, ...]:
    """Return fixed categories only, so diagnostics never disclose sensitive values."""
    categories: list[str] = []
    encoded = _canonical(context).decode("utf-8").lower()
    fields = {str(field).lower() for field in sensitive_fields}
    if any(marker.lower() in encoded for marker in markers):
        categories.append("sealed_marker")
    if any(json.dumps(field).lower() in encoded for field in fields):
        categories.append("sensitive_field")
    return tuple(categories)


def _journal_digest(journal: Any) -> str:
    digest = getattr(journal, "digest", None)
    if digest is None:
        raise TypeError("journal must provide digest")
    return str(digest())


def _archive_type() -> Any:
    try:
        from loom_evolve.archive import Archive
    except ImportError:
        return None
    return Archive
