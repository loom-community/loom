"""Hand-checkable scorer math and explicit capability/edge outcomes."""

from __future__ import annotations

import math
import unittest

from loomia_eval.scorers import score_generation, score_multiple_choice, score_ppl_bpb
from loomia_eval.tasks import Task

from tests.support import FixtureAdapter, UnsupportedFixture


class ScorerTest(unittest.TestCase):
    def setUp(self):
        self.adapter = FixtureAdapter()

    def test_ppl_and_bpb_use_natural_log_nll_and_byte_denominator(self):
        task = Task(id="p", kind="ppl_bpb", data={"tokens": [1, 2, 3], "byte_count": 3})
        result = score_ppl_bpb(task, self.adapter)
        nll = 0.6
        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(result.value["ppl"], math.exp(nll / 3))
        self.assertAlmostEqual(result.value["bpb"], nll / math.log(2) / 3)
        self.assertEqual(result.details["token_count"], 3)
        self.assertEqual(result.details["byte_count"], 3)

    def test_empty_tokens_and_zero_bytes_are_explicit_errors_not_nan(self):
        empty = Task(id="empty", kind="ppl_bpb", data={"tokens": [], "byte_count": 0})
        self.assertEqual(score_ppl_bpb(empty, self.adapter).status, "error")
        zero_bytes = Task(id="zero", kind="ppl_bpb", data={"tokens": [1], "byte_count": 0})
        result = score_ppl_bpb(zero_bytes, self.adapter)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.details["code"], "invalid_byte_count")

    def test_multiple_choice_selects_highest_sum_and_reports_tie_rule(self):
        task = Task(id="mc", kind="multiple_choice", data={
            "context": "2+2=", "choices": ["3", "4"], "answer": 1,
        })
        result = score_multiple_choice(task, self.adapter)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.details["predicted_index"], 1)
        self.assertEqual(result.details["normalization"], "sum")

    def test_generation_exact_and_contains_are_literal(self):
        exact = Task(id="exact", kind="generation", data={
            "prompt": "empty", "target": "", "mode": "exact", "max_tokens": 4,
        })
        contains = Task(id="contains", kind="generation", data={
            "prompt": "hello", "target": "world", "mode": "contains", "max_tokens": 20,
        })
        self.assertEqual(score_generation(exact, self.adapter).value, 1.0)
        result = score_generation(contains, self.adapter)
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.details["normalization"], "none")

    def test_unsupported_logprob_capability_is_visible(self):
        task = Task(id="p", kind="ppl_bpb", data={"tokens": [1], "byte_count": 1})
        result = score_ppl_bpb(task, UnsupportedFixture())
        self.assertEqual(result.status, "unsupported")
        self.assertIsNone(result.value)
        self.assertEqual(result.details["code"], "unsupported_capability")


if __name__ == "__main__":
    unittest.main()