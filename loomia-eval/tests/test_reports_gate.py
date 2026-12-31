"""Deterministic reports and fail-closed baseline regression gates."""

from __future__ import annotations

import json
import unittest

from loomia_eval.gate import GatePolicy, check_gate
from loomia_eval.reports import build_report, diff_baseline, render_json, render_markdown
from loomia_eval.scorers import score_generation, score_multiple_choice, score_ppl_bpb
from loomia_eval.tasks import TaskSet

from tests.support import FixtureAdapter
from tests.test_tasks import VALID, write_records


class ReportGateTest(unittest.TestCase):
    def setUp(self):
        self.path, _ = write_records(VALID)
        self.task_set = TaskSet.load(self.path)
        adapter = FixtureAdapter()
        self.results = [
            score_ppl_bpb(self.task_set.tasks[0], adapter),
            score_multiple_choice(self.task_set.tasks[1], adapter),
            score_generation(self.task_set.tasks[2], adapter),
        ]
        self.adapter = adapter

    def tearDown(self):
        self.path.unlink(missing_ok=True)

    def report(self, baseline=None):
        return build_report(
            self.task_set,
            self.adapter,
            self.results,
            seed=17,
            config={"scorer": "fixture-v1", "temperature": 0.0},
            timestamp="2026-12-31T00:00:00Z",
            baseline=baseline,
        )

    def test_json_and_markdown_are_deterministic_and_share_metadata(self):
        report = self.report()
        first, second = render_json(report), render_json(report)
        self.assertEqual(first, second)
        markdown = render_markdown(report)
        self.assertIn(report["task_manifest"]["sha256"], markdown)
        self.assertIn("deterministic-fixture", markdown)
        self.assertIn("multiple_choice", markdown)
        self.assertNotIn("api_key", first)
        self.assertNotIn(str(self.path), first)
        self.assertEqual(json.loads(first), report)

    def test_baseline_diff_is_present_and_gate_passes_unchanged(self):
        baseline = self.report()
        current = self.report(baseline)
        self.assertEqual(current["baseline_diff"]["compatible"], True)
        gate = check_gate(current, baseline, GatePolicy(
            required_metrics=("ppl", "bpb", "multiple_choice_accuracy", "generation_contains_accuracy"),
            tolerances={"ppl": 0.0, "bpb": 0.0, "multiple_choice_accuracy": 0.0,
                        "generation_contains_accuracy": 0.0},
        ))
        self.assertTrue(gate.passed, gate.failures)

    def test_gate_fails_on_worse_metric_missing_metric_and_incompatible_digest(self):
        baseline = self.report()
        worse = self.report()
        worse["metrics"]["multiple_choice_accuracy"] = 0.0
        worse["metrics"].pop("generation_contains_accuracy")
        worse["task_manifest"]["sha256"] = "0" * 64
        gate = check_gate(worse, baseline, GatePolicy(
            required_metrics=("multiple_choice_accuracy", "generation_contains_accuracy"),
            tolerances={"multiple_choice_accuracy": 0.0, "generation_contains_accuracy": 0.0},
        ))
        self.assertFalse(gate.passed)
        codes = {failure["code"] for failure in gate.failures}
        self.assertIn("incompatible_baseline", codes)
        self.assertIn("missing_metric", codes)
        self.assertIn("regression", codes)

    def test_gate_requires_explicit_threshold_for_required_metric(self):
        report = self.report()
        gate = check_gate(report, report, GatePolicy(required_metrics=("ppl",), tolerances={}))
        self.assertFalse(gate.passed)
        self.assertEqual(gate.failures[0]["code"], "threshold_missing")

    def test_adapter_identity_mismatch_is_incompatible(self):
        baseline = self.report()
        current = self.report()
        current["adapter"] = {"kind": "openai_compatible_endpoint", "name": "local", "model": "m"}
        self.assertFalse(current["adapter"] == baseline["adapter"])
        self.assertIn("adapter_identity", diff_baseline(current, baseline)["incompatibilities"])

    def test_sensitive_config_values_are_redacted_from_report(self):
        report = build_report(
            self.task_set,
            self.adapter,
            self.results,
            seed=17,
            config={"api_key": "do-not-print", "nested": {"credential": "redacted-test-value", "safe": "yes"}},
            timestamp="2026-12-31T00:00:00Z",
        )
        rendered = render_json(report)
        self.assertNotIn("do-not-print", rendered)
        self.assertNotIn("redacted-test-value", rendered)
        self.assertIn("<redacted>", rendered)


if __name__ == "__main__":
    unittest.main()