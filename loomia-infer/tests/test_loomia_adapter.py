"""Contract tests for the real loomia model at the Infer adapter boundary."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

from loomia_infer import ModelAdapter, make_server
from loomia_infer.adapter import LoomiaAdapter

try:
    import torch
    from loomia import GPT, Config
except ModuleNotFoundError:  # pragma: no cover - exercised by environments without Torch.
    torch = None
    Config = GPT = None


@unittest.skipUnless(torch is not None, "LoomiaAdapter tests require the optional loomia/Torch boundary")
class LoomiaAdapterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.cfg = Config(d_model=32, n_layer=2, n_head=2, ctx_len=32, ffn_dim=64)
        self.model = GPT(self.cfg).eval()
        self.adapter = LoomiaAdapter(self.model, name="tiny-local", model_name="loomia-test-v1")

    def test_identity_and_public_model_adapter_contract(self):
        self.assertIsInstance(self.adapter, ModelAdapter)
        self.assertEqual(self.adapter.identity.kind, "loomia")
        self.assertEqual(self.adapter.identity.name, "tiny-local")
        self.assertEqual(self.adapter.identity.model, "loomia-test-v1")
        self.assertEqual(
            self.adapter.identity.to_dict(),
            {"kind": "loomia", "name": "tiny-local", "model": "loomia-test-v1"},
        )
        self.assertEqual(self.adapter.vocab_size, self.cfg.vocab_size)
        self.assertEqual(self.adapter.n_layer, self.cfg.n_layer)
        self.assertEqual(self.adapter.kv_dim, self.cfg.d_model)
        self.assertEqual(self.adapter.max_context, self.cfg.ctx_len)

    def test_forward_returns_python_float_rows_with_expected_shape(self):
        logits = self.adapter.forward([3, 19, 7])
        self.assertEqual(len(logits), 3)
        self.assertTrue(all(len(row) == self.cfg.vocab_size for row in logits))
        self.assertTrue(all(type(value) is float for row in logits for value in row))

    def test_cache_prefill_and_multi_token_decode_match_uncached_logits(self):
        tokens = [3, 19, 7, 41, 2, 11, 29]
        uncached = self.adapter.forward(tokens)
        cache = self.adapter.new_cache()
        prefill = self.adapter.forward(tokens[:3], cache=cache, start_pos=0)
        decode = self.adapter.forward(tokens[3:], cache=cache, start_pos=3)
        cached = prefill + decode
        self.assertEqual(len(cached), len(uncached))
        for expected, actual in zip(uncached, cached):
            self.assertEqual(len(expected), len(actual))
            for expected_value, actual_value in zip(expected, actual):
                self.assertAlmostEqual(expected_value, actual_value, places=5)
        self.assertEqual(cache.length, len(tokens))
        self.assertEqual(len(cache._keys), self.cfg.n_layer)
        self.assertEqual(len(cache._keys[0][0]), self.cfg.d_model)
        self.assertEqual(cache._loomia_tensor_cache[0][0].shape, (1, self.cfg.n_head, 7, self.cfg.head_dim))
        self.assertEqual(cache._loomia_tensor_cache[0][0].dtype, next(self.model.parameters()).dtype)

    def test_cache_position_and_owner_are_validated(self):
        cache = self.adapter.new_cache()
        self.adapter.forward([1, 2], cache=cache, start_pos=0)
        with self.assertRaisesRegex(ValueError, "cached length"):
            self.adapter.forward([3], cache=cache, start_pos=0)
        foreign = LoomiaAdapter(self.model, name="other")
        with self.assertRaisesRegex(ValueError, "created by this adapter"):
            foreign.forward([3], cache=cache, start_pos=2)
        cache._keys[1].pop()
        with self.assertRaisesRegex(ValueError, "layer lengths"):
            self.adapter.forward([3], cache=cache, start_pos=2)

    def test_checkpoint_constructor_loads_real_loomia_format(self):
        from loomia import save

        path = Path(self.id() + ".pt")
        try:
            save(self.model, str(path))
            loaded = LoomiaAdapter.from_checkpoint(path, name="loaded", model_name="tiny-loaded")
            self.assertEqual(loaded.identity.name, "loaded")
            self.assertEqual(loaded.identity.model, "tiny-loaded")
            expected = self.adapter.forward([4, 5])
            actual = loaded.forward([4, 5])
            for expected_row, actual_row in zip(expected, actual):
                for expected_value, actual_value in zip(expected_row, actual_row):
                    self.assertAlmostEqual(expected_value, actual_value, places=5)
        finally:
            path.unlink(missing_ok=True)

    def test_eval_fixture_task_round_trips_through_local_infer_service(self):
        task_path = Path(__file__).resolve().parents[2] / "loomia-eval" / "fixtures" / "tiny_tasks.jsonl"
        tasks = [json.loads(line) for line in task_path.read_text().splitlines() if line.strip()]
        task = next(task for task in tasks if task["kind"] == "generation")
        server = make_server(self.adapter, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            from loomia_eval.adapters import OpenAICompatibleAdapter

            endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1/completions"
            eval_adapter = OpenAICompatibleAdapter(endpoint, model="loomia-test-v1", allow_network=True)
            max_tokens = min(task["max_tokens"], self.cfg.ctx_len - len(task["prompt"].encode()))
            first = eval_adapter.generate(task["prompt"], max_tokens=max_tokens, seed=23)
            second = eval_adapter.generate(task["prompt"], max_tokens=max_tokens, seed=23)
            self.assertIsInstance(first, str)
            self.assertEqual(first, second)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
