"""Metric definitions verified against a controlled clock, not wall-clock luck."""

from __future__ import annotations

import unittest

from loomia_infer.metrics import RequestTimer


class FakeClock:
    def __init__(self, readings):
        self.readings = list(readings)
        self.calls = 0

    def __call__(self) -> float:
        value = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        return value


class MetricsTest(unittest.TestCase):
    def test_ttft_tpot_and_throughput_use_the_documented_definitions(self):
        # start=0, first token=2, second=3, third=5, finish=6
        clock = FakeClock([0.0, 2.0, 3.0, 5.0, 6.0])
        timer = RequestTimer("r1", prompt_tokens=4, clock=clock)
        for _ in range(3):
            timer.on_token()
        metrics = timer.finish()
        self.assertEqual(metrics.request_id, "r1")
        self.assertEqual(metrics.prompt_tokens, 4)
        self.assertEqual(metrics.output_tokens, 3)
        self.assertAlmostEqual(metrics.ttft, 2.0)
        self.assertAlmostEqual(metrics.tpot, 1.5)  # (5 - 2) / (3 - 1)
        self.assertAlmostEqual(metrics.duration, 6.0)
        self.assertAlmostEqual(metrics.throughput, 0.5)  # 3 tokens / 6 s

    def test_single_token_has_zero_tpot(self):
        clock = FakeClock([1.0, 3.0, 4.0])
        timer = RequestTimer("r2", prompt_tokens=2, clock=clock)
        timer.on_token()
        metrics = timer.finish()
        self.assertAlmostEqual(metrics.ttft, 2.0)
        self.assertEqual(metrics.tpot, 0.0)
        self.assertAlmostEqual(metrics.throughput, 1.0 / 3.0)

    def test_no_tokens_reports_zeros_without_dividing_by_zero(self):
        clock = FakeClock([2.0, 2.0])
        metrics = RequestTimer("r3", prompt_tokens=1, clock=clock).finish()
        self.assertEqual(metrics.output_tokens, 0)
        self.assertEqual(metrics.ttft, 0.0)
        self.assertEqual(metrics.tpot, 0.0)
        self.assertEqual(metrics.throughput, 0.0)



if __name__ == "__main__":
    unittest.main()