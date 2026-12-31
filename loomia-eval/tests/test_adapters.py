"""Adapter identity/capability boundaries and opt-in network safety."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loomia_eval.adapters import (
    AdapterIdentity,
    LocalCheckpointAdapter,
    NetworkDisabled,
    OpenAICompatibleAdapter,
    UnsupportedCapability,
)


class AdapterTest(unittest.TestCase):
    def tearDown(self):
        for path in getattr(self, "paths", []):
            path.unlink(missing_ok=True)

    def checkpoint(self, payload=None):
        payload = payload or {
            "format": "loomia-eval-checkpoint-v1",
            "identity": {"name": "fixture-checkpoint", "model": "tiny-v1"},
            "token_logprobs": {"1,2,3": [-0.1, -0.2, -0.3]},
            "choice_loglikelihood": {"2+2=\u001f3": -2.0, "2+2=\u001f4": -0.1},
            "generation": {"hello": "say hello world"},
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
            path = Path(handle.name)
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.paths = getattr(self, "paths", []) + [path]
        return path

    def test_local_checkpoint_loads_identity_and_declared_operations(self):
        adapter = LocalCheckpointAdapter(self.checkpoint())
        self.assertEqual(adapter.identity.kind, "local_checkpoint")
        self.assertEqual(adapter.identity.name, "fixture-checkpoint")
        self.assertEqual(adapter.token_logprobs([1, 2, 3]), [-0.1, -0.2, -0.3])
        self.assertEqual(adapter.choice_loglikelihood("2+2=", "4"), -0.1)
        self.assertEqual(adapter.generate("hello", max_tokens=20, seed=4), "say hello world")

    def test_local_checkpoint_rejects_unknown_format_and_missing_operation(self):
        path = self.checkpoint({"format": "wrong"})
        with self.assertRaises(ValueError):
            LocalCheckpointAdapter(path)
        path = self.checkpoint({"format": "loomia-eval-checkpoint-v1", "identity": {"name": "x"}})
        adapter = LocalCheckpointAdapter(path)
        with self.assertRaises(UnsupportedCapability):
            adapter.generate("x", max_tokens=2)

    def test_adapter_identity_is_json_safe_and_does_not_include_path_or_secret(self):
        identity = AdapterIdentity(kind="endpoint", name="local", model="m", endpoint="http://127.0.0.1")
        rendered = json.dumps(identity.to_dict())
        self.assertIn("endpoint", rendered)
        self.assertNotIn("Authorization", rendered)
        self.assertNotIn("api_key", rendered)

    def test_endpoint_network_is_disabled_by_default_and_never_called(self):
        adapter = OpenAICompatibleAdapter("http://127.0.0.1:9/v1/completions", model="local")
        with patch("urllib.request.urlopen") as urlopen:
            with self.assertRaises(NetworkDisabled):
                adapter.generate("hello", max_tokens=2)
            urlopen.assert_not_called()
        self.assertEqual(adapter.identity.kind, "openai_compatible_endpoint")
        self.assertEqual(adapter.identity.endpoint, "http://127.0.0.1:9/v1/completions")

    def test_endpoint_logprob_operations_fail_explicitly_when_not_declared(self):
        adapter = OpenAICompatibleAdapter("http://127.0.0.1:9/v1/completions", model="local")
        with self.assertRaises(NetworkDisabled):
            adapter.token_logprobs([1, 2])
        self.assertEqual(adapter.capabilities, frozenset({"generation"}))


if __name__ == "__main__":
    unittest.main()