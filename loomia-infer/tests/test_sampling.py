"""Sampling contract: temperature/top-k/top-p filtering and seeded reproducibility."""

from __future__ import annotations

import random
import unittest

from loomia_infer.sampling import SamplingParams, sample


class SamplingTest(unittest.TestCase):
    def test_zero_temperature_is_greedy(self):
        logits = [0.1, 2.0, -1.0]
        params = SamplingParams(temperature=0.0, seed=7)
        for _ in range(5):
            self.assertEqual(sample(logits, params, random.Random(7)), 1)

    def test_top_k_one_is_greedy_even_at_high_temperature(self):
        params = SamplingParams(temperature=5.0, top_k=1, seed=3)
        self.assertEqual(sample([0.1, 2.0, -1.0], params, random.Random(3)), 1)

    def test_top_p_keeps_only_the_nucleus(self):
        params = SamplingParams(temperature=1.0, top_p=0.5, seed=11)
        rng = random.Random(11)
        for _ in range(20):
            self.assertEqual(sample([10.0, -10.0, -10.0], params, rng), 0)

    def test_same_seed_replays_the_same_tokens(self):
        logits = [0.5, 0.4, 0.3, 0.2]
        params = SamplingParams(temperature=1.0, seed=42)
        first = [sample(logits, params, random.Random(42)) for _ in range(1)]
        rng_a, rng_b = random.Random(42), random.Random(42)
        seq_a = [sample(logits, params, rng_a) for _ in range(20)]
        seq_b = [sample(logits, params, rng_b) for _ in range(20)]
        self.assertEqual(seq_a, seq_b)
        self.assertEqual(first[0], seq_a[0])

    def test_positive_temperature_can_pick_a_non_argmax_token(self):
        logits = [1.0, 0.9]
        params = SamplingParams(temperature=1.0, seed=5)
        rng = random.Random(5)
        draws = {sample(logits, params, rng) for _ in range(50)}
        self.assertEqual(draws, {0, 1})

    def test_top_k_limits_the_candidate_set(self):
        params = SamplingParams(temperature=1.0, top_k=2, seed=17)
        rng = random.Random(17)
        draws = {sample([3.0, 2.0, -5.0, -5.0], params, rng) for _ in range(60)}
        self.assertTrue(draws <= {0, 1})
        self.assertEqual(draws, {0, 1})

    def test_invalid_parameters_and_empty_logits_are_rejected(self):
        for kwargs in (
            {"temperature": -0.1},
            {"top_k": -1},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"max_tokens": 0},
        ):
            with self.assertRaises(ValueError):
                SamplingParams(**kwargs)
        with self.assertRaises(ValueError):
            sample([], SamplingParams(), random.Random(0))


if __name__ == "__main__":
    unittest.main()