"""The documented public surface is importable from the package root."""

from __future__ import annotations

import unittest

import loomia_infer


class PublicApiTest(unittest.TestCase):
    def test_root_exports_the_engine_contract(self):
        expected = {
            "DONE", "Engine", "Handle", "KVCache", "LoomiaAdapter", "ModelAdapter", "ModelIdentity", "QueueFull", "Request",
            "RequestMetrics", "RequestTimer", "SamplingParams", "Scheduler", "Token",
            "make_server", "sample", "serve",
        }
        self.assertEqual(set(loomia_infer.__all__), expected)
        for name in expected:
            self.assertTrue(hasattr(loomia_infer, name), name)


if __name__ == "__main__":
    unittest.main()