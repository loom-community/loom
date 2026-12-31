"""Scheduler contract: bounded admission, per-step retirement, isolation, backpressure."""

from __future__ import annotations

import unittest

from loomia_infer.engine import Engine, Request
from loomia_infer.metrics import RequestMetrics
from loomia_infer.sampling import SamplingParams
from loomia_infer.scheduler import DONE, QueueFull, Scheduler

from tests.toy_model import ToyAdapter


def drain(handle):
    items = []
    while True:
        item = handle.queue.get(timeout=5)
        if item is DONE:
            return items
        items.append(item)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.adapter = ToyAdapter()

    def request(self, rid, max_tokens, seed=7):
        return Request(
            prompt=(1, 2, 3),
            params=SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed),
            request_id=rid,
        )

    def test_admission_is_bounded_by_max_batch(self):
        sched = Scheduler(self.adapter, max_batch=2, max_waiting=8)
        for i in range(5):
            sched.submit(self.request(f"r{i}", 3))
        self.assertEqual(sched.running_count, 0)
        sched.step()
        self.assertEqual(sched.running_count, 2)
        self.assertEqual(sched.waiting_count, 3)

    def test_finished_slot_is_refilled_without_draining_the_batch(self):
        sched = Scheduler(self.adapter, max_batch=2)
        short = sched.submit(self.request("short", 1))
        long = sched.submit(self.request("long", 4))
        third = sched.submit(self.request("third", 2))
        sched.step()  # short emits its only token
        sched.step()  # short retires; third is admitted while long is still decoding
        self.assertEqual(sched.waiting_count, 0)
        self.assertEqual(sched.running_count, 2)
        self.assertLess(long.queue.qsize(), 4)
        self.assertIsInstance(drain(short)[-1], RequestMetrics)
        sched.run()
        self.assertEqual(drain(third)[0].index, 0)
        self.assertEqual(drain(long)[-1].output_tokens, 4)

    def test_run_completes_every_request_with_its_own_metrics(self):
        sched = Scheduler(self.adapter, max_batch=2)
        handles = [sched.submit(self.request(f"r{i}", 3)) for i in range(4)]
        metrics = sched.run()
        self.assertEqual(len(metrics), 4)
        self.assertEqual({m.request_id for m in metrics}, {f"r{i}" for i in range(4)})
        for handle in handles:
            items = drain(handle)
            self.assertEqual([t.index for t in items[:-1]], [0, 1, 2])
            self.assertEqual(items[-1].output_tokens, 3)
        self.assertEqual(sched.running_count, 0)
        self.assertEqual(sched.waiting_count, 0)

    def test_waiting_queue_full_applies_backpressure(self):
        sched = Scheduler(self.adapter, max_batch=1, max_waiting=2)
        sched.submit(self.request("a", 2))
        sched.submit(self.request("b", 2))
        self.assertEqual(sched.waiting_count, 2)
        with self.assertRaises(QueueFull):
            sched.submit(self.request("c", 2))

    def test_batched_tokens_match_solo_engine_runs(self):
        solo = Engine(self.adapter)
        expected = {
            rid: [t.token_id for t in solo.generate(self.request(rid, 4))]
            for rid in ("x", "y", "z")
        }
        sched = Scheduler(self.adapter, max_batch=2)
        handles = {rid: sched.submit(self.request(rid, 4)) for rid in expected}
        sched.run()
        for rid, want in expected.items():
            items = drain(handles[rid])
            self.assertEqual([t.token_id for t in items[:-1]], want)

    def test_bad_request_errors_only_its_own_handle(self):
        sched = Scheduler(self.adapter, max_batch=2)
        bad = sched.submit(Request(prompt=(), request_id="bad"))
        good = sched.submit(self.request("good", 2))
        sched.run()
        bad_items = drain(bad)
        self.assertIsInstance(bad_items[-1], ValueError)
        good_items = drain(good)
        self.assertEqual(good_items[-1].output_tokens, 2)

    def test_step_on_idle_scheduler_is_a_noop(self):
        sched = Scheduler(self.adapter)
        self.assertEqual(sched.step(), 0)
        self.assertEqual(sched.run(), [])


if __name__ == "__main__":
    unittest.main()