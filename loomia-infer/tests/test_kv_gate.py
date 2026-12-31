"""Mandatory KV gate: cache-off versus cache-on logits must agree, position by position.

The mutation harness (tests/mutate_cache.py) deliberately breaks cache concatenation
and requires this test to fail; a permanently failing gate is not acceptable.
"""

from __future__ import annotations

import unittest

from loomia_infer.cache import KVCache

from tests.toy_model import ToyAdapter

TOLERANCE = 1e-9


class KVGateTest(unittest.TestCase):
    def setUp(self):
        self.adapter = ToyAdapter()
        self.tokens = [3, 1, 4, 1, 5, 9, 2, 6]

    def assert_logits_close(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for pos, (want, got) in enumerate(zip(expected, actual)):
            self.assertEqual(len(want), len(got))
            for vocab, (a, b) in enumerate(zip(want, got)):
                self.assertLessEqual(
                    abs(a - b),
                    TOLERANCE,
                    f"logit mismatch at position {pos}, vocab {vocab}: {a} != {b}",
                )

    def test_full_decode_cache_on_matches_cache_off(self):
        off = self.adapter.forward(self.tokens, cache=None, start_pos=0)
        cache = self.adapter.new_cache()
        on = []
        for pos, token in enumerate(self.tokens):
            on.append(self.adapter.forward([token], cache=cache, start_pos=pos)[-1])
        self.assertEqual(cache.length, len(self.tokens))
        self.assert_logits_close(off, on)

    def test_prefill_then_decode_matches_cache_off(self):
        off = self.adapter.forward(self.tokens, cache=None, start_pos=0)
        cache = self.adapter.new_cache()
        prompt, rest = self.tokens[:3], self.tokens[3:]
        on = list(self.adapter.forward(prompt, cache=cache, start_pos=0))
        for token in rest:
            on.append(self.adapter.forward([token], cache=cache, start_pos=cache.length)[-1])
        self.assert_logits_close(off, on)

    def test_cache_off_is_repeatable_and_cache_on_is_position_checked(self):
        first = self.adapter.forward(self.tokens, cache=None, start_pos=0)
        second = self.adapter.forward(self.tokens, cache=None, start_pos=0)
        self.assert_logits_close(first, second)
        cache = self.adapter.new_cache()
        self.adapter.forward(self.tokens[:2], cache=cache, start_pos=0)
        with self.assertRaises(ValueError):
            self.adapter.forward([7], cache=cache, start_pos=0)
        with self.assertRaises(ValueError):
            self.adapter.forward([7], cache=cache, start_pos=5)

    def test_cached_context_overflow_is_rejected(self):
        adapter = ToyAdapter(max_context=4)
        cache = adapter.new_cache()
        adapter.forward([1, 2, 3], cache=cache, start_pos=0)
        with self.assertRaises(ValueError):
            adapter.forward([4, 5], cache=cache, start_pos=3)

    def test_requests_do_not_share_cache_state(self):
        shared_tokens = self.tokens[:4]
        off = self.adapter.forward(shared_tokens, cache=None, start_pos=0)
        cache_a, cache_b = self.adapter.new_cache(), self.adapter.new_cache()
        self.adapter.forward([9, 9], cache=cache_a, start_pos=0)
        on = list(self.adapter.forward(shared_tokens, cache=cache_b, start_pos=0))
        self.assert_logits_close(off, on)
        self.assertIsInstance(cache_b, KVCache)


if __name__ == "__main__":
    unittest.main()