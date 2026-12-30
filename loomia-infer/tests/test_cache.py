"""KV cache contract: concatenation order, position plumbing, and rejection rules."""

from __future__ import annotations

import unittest

from loomia_infer.cache import KVCache


class KVCacheTest(unittest.TestCase):
    def test_extend_concatenates_cached_prefix_before_new_rows(self):
        cache = KVCache(n_layer=2, kv_dim=2, max_context=8)
        keys, values = cache.extend(0, [[1.0, 2.0]], [[10.0, 20.0]])
        self.assertEqual(keys, [[1.0, 2.0]])
        keys, values = cache.extend(0, [[3.0, 4.0]], [[30.0, 40.0]])
        self.assertEqual(keys, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(values, [[10.0, 20.0], [30.0, 40.0]])
        self.assertEqual(cache.length, 2)

    def test_layers_are_independent_and_grow_in_lockstep(self):
        cache = KVCache(n_layer=2, kv_dim=1, max_context=4)
        cache.extend(0, [[1.0]], [[-1.0]])
        cache.extend(1, [[2.0]], [[-2.0]])
        self.assertEqual(cache.extend(0, [[3.0]], [[-3.0]])[0], [[1.0], [3.0]])
        self.assertEqual(cache.extend(1, [[4.0]], [[-4.0]])[0], [[2.0], [4.0]])
        self.assertEqual(cache.length, 2)

    def test_start_pos_must_equal_cached_length(self):
        cache = KVCache(n_layer=1, kv_dim=1, max_context=4)
        cache.check_position(0)
        cache.extend(0, [[1.0], [2.0]], [[1.0], [2.0]])
        cache.check_position(2)
        with self.assertRaises(ValueError):
            cache.check_position(0)
        with self.assertRaises(ValueError):
            cache.check_position(3)

    def test_context_overflow_is_rejected_without_partial_append(self):
        cache = KVCache(n_layer=1, kv_dim=1, max_context=2)
        cache.extend(0, [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            cache.extend(0, [[2.0], [3.0]], [[2.0], [3.0]])
        self.assertEqual(cache.length, 1)

    def test_bad_shape_layer_and_empty_rows_are_rejected(self):
        cache = KVCache(n_layer=1, kv_dim=2, max_context=4)
        with self.assertRaises(ValueError):
            cache.extend(0, [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            cache.extend(0, [[1.0, 2.0]], [[1.0]])
        with self.assertRaises(ValueError):
            cache.extend(0, [], [])
        with self.assertRaises(IndexError):
            cache.extend(1, [[1.0, 2.0]], [[1.0, 2.0]])
        self.assertEqual(cache.length, 0)

    def test_constructor_rejects_non_positive_geometry(self):
        for kwargs in (
            {"n_layer": 0, "kv_dim": 1, "max_context": 4},
            {"n_layer": 1, "kv_dim": 0, "max_context": 4},
            {"n_layer": 1, "kv_dim": 1, "max_context": 0},
        ):
            with self.assertRaises(ValueError):
                KVCache(**kwargs)


if __name__ == "__main__":
    unittest.main()