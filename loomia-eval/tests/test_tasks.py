"""Task JSONL schema, digest fixation, and deterministic manifest tests."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from loomia_eval.tasks import DigestMismatch, TaskSchemaError, TaskSet

VALID = [
    {"id": "p1", "kind": "ppl_bpb", "tokens": [1, 2, 3], "byte_count": 3},
    {"id": "m1", "kind": "multiple_choice", "context": "2+2=",
     "choices": ["3", "4"], "answer": 1},
    {"id": "g1", "kind": "generation", "prompt": "hello", "target": "world",
     "mode": "contains", "max_tokens": 8},
]


def write_records(records: list[dict], trailing_newline: bool = True) -> tuple[Path, bytes]:
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as handle:
        path = Path(handle.name)
    payload = "\n".join(json.dumps(record, sort_keys=True) for record in records)
    if trailing_newline:
        payload += "\n"
    data = payload.encode("utf-8")
    path.write_bytes(data)
    return path, data


class TaskSetTest(unittest.TestCase):
    def tearDown(self):
        for path in getattr(self, "paths", []):
            path.unlink(missing_ok=True)

    def make_file(self, records=VALID):
        path, data = write_records(records)
        self.paths = getattr(self, "paths", []) + [path]
        return path, data

    def test_load_records_exact_bytes_digest_and_schema(self):
        path, data = self.make_file()
        task_set = TaskSet.load(path)
        self.assertEqual(task_set.manifest.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(task_set.manifest.task_count, 3)
        self.assertEqual(task_set.manifest.schema_version, 1)
        self.assertEqual([task.id for task in task_set.tasks], ["p1", "m1", "g1"])
        self.assertEqual(task_set.tasks[0].byte_count, 3)

    def test_expected_digest_fixes_the_exact_input_and_rejects_tampering(self):
        path, data = self.make_file()
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(TaskSet.load(path, expected_sha256=digest).manifest.sha256, digest)
        path.write_bytes(data + b"\n")
        with self.assertRaises(DigestMismatch):
            TaskSet.load(path, expected_sha256=digest)

    def test_duplicate_ids_unknown_kind_and_missing_fields_fail_schema(self):
        cases = [
            VALID[:1] + [dict(VALID[0])],
            [{"id": "x", "kind": "unknown"}],
            [{"id": "x", "kind": "ppl_bpb", "tokens": []}],
            [{"id": "x", "kind": "multiple_choice", "context": "x",
              "choices": ["a", "b"]}],
            [{"id": "x", "kind": "generation", "prompt": "x", "target": "y",
              "mode": "semantic"}],
        ]
        for records in cases:
            path, _ = self.make_file(records)
            with self.assertRaises(TaskSchemaError):
                TaskSet.load(path)

    def test_malformed_json_blank_line_and_invalid_types_fail_schema(self):
        raw_cases = [b"not-json\n", b"{}\n", b"\n", b'{"id": 1, "kind": "generation"}\n']
        for raw in raw_cases:
            path, _ = write_records([])
            self.paths = getattr(self, "paths", []) + [path]
            path.write_bytes(raw)
            with self.assertRaises(TaskSchemaError):
                TaskSet.load(path)

    def test_digest_is_stable_for_repeated_loads_and_path_is_not_manifest_identity(self):
        path, _ = self.make_file()
        first, second = TaskSet.load(path), TaskSet.load(path)
        self.assertEqual(first.manifest, second.manifest)
        self.assertNotIn(str(path), first.manifest.to_dict().values())

    def test_invalid_digest_format_is_rejected(self):
        path, _ = self.make_file()
        with self.assertRaises(DigestMismatch):
            TaskSet.load(path, expected_sha256="not-a-sha256")


if __name__ == "__main__":
    unittest.main()