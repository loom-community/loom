"""Engine contract: adapter boundary, prefill/decode split, streaming, and limits."""

from __future__ import annotations

import unittest

from loomia_infer.adapter import ModelAdapter
from loomia_infer.engine import Engine, Request
from loomia_infer.sampling import SamplingParams

from tests.toy_model import ToyAdapter


class RecordingAdapter(ToyAdapter):
    """Toy adapter that records the (tokens, start_pos, cached_length) of every call."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls: list[tuple[tuple[int, ...], int, int | None]] = []

    def forward(self, tokens, *, cache=None, start_pos=0):
        self.calls.append((tuple(tokens), start_pos, None if cache is None else cache.length))
        return super().forward(tokens, cache=cache, start_pos=start_pos)


class EngineTest(unittest.TestCase):
    def test_toy_adapter_satisfies_the_public_protocol(self):
        self.assertIsInstance(ToyAdapter(), ModelAdapter)

    def test_prefill_is_one_call_then_one_call_per_decode_step(self):
        adapter = RecordingAdapter()
        engine = Engine(adapter)
        request = Request(prompt=(3, 1, 4), params=SamplingParams(temperature=0.0, max_tokens=3))
        tokens = [step.token_id for step in engine.generate(request)]
        self.assertEqual(len(tokens), 3)
        self.assertEqual(adapter.calls[0], ((3, 1, 4), 0, 0))
        self.assertEqual([c[0] for c in adapter.calls[1:]], [(t,) for t in tokens[:-1]])
        self.assertEqual([c[1] for c in adapter.calls[1:]], [3, 4])
        self.assertEqual([c[2] for c in adapter.calls[1:]], [3, 4])

    def test_streaming_yields_before_generation_finishes(self):
        adapter = RecordingAdapter()
        stream = Engine(adapter).generate(
            Request(prompt=(1, 2), params=SamplingParams(temperature=0.0, max_tokens=4))
        )
        first = next(stream)
        self.assertEqual(first.index, 0)
        self.assertEqual(len(adapter.calls), 1)
        second = next(stream)
        self.assertEqual(second.index, 1)
        self.assertEqual(len(adapter.calls), 2)
        stream.close()

    def test_same_seed_replays_identical_tokens(self):
        adapter = ToyAdapter()
        engine = Engine(adapter)
        params = SamplingParams(temperature=1.0, seed=99, max_tokens=6)
        request = Request(prompt=(5, 6, 7), params=params)
        first = [s.token_id for s in engine.generate(request)]
        second = [s.token_id for s in engine.generate(request)]
        self.assertEqual(first, second)

    def test_stop_token_ends_generation_without_emitting_it(self):
        adapter = ToyAdapter()
        engine = Engine(adapter)
        greedy = [s.token_id for s in engine.generate(
            Request(prompt=(2, 3), params=SamplingParams(temperature=0.0, max_tokens=5)))]
        stopped = [s.token_id for s in engine.generate(
            Request(prompt=(2, 3),
                    params=SamplingParams(temperature=0.0, max_tokens=5, stop=(greedy[1],))))]
        self.assertEqual(stopped, greedy[:1])

    def test_requests_do_not_leak_cache_between_runs(self):
        adapter = RecordingAdapter()
        engine = Engine(adapter)
        request = Request(prompt=(1, 2, 3), params=SamplingParams(temperature=0.0, max_tokens=2))
        list(engine.generate(request))
        adapter.calls.clear()
        list(engine.generate(request))
        self.assertEqual(adapter.calls[0], ((1, 2, 3), 0, 0))

    def test_empty_prompt_and_context_overflow_are_rejected(self):
        engine = Engine(ToyAdapter(max_context=4))
        with self.assertRaises(ValueError):
            list(engine.generate(Request(prompt=())))
        with self.assertRaises(ValueError):
            list(engine.generate(Request(prompt=(1, 2, 3),
                                         params=SamplingParams(max_tokens=2))))
        with self.assertRaises(ValueError):
            list(engine.generate(Request(prompt=(1, 2, 3, 4, 5))))

    def test_unknown_token_ids_are_rejected(self):
        engine = Engine(ToyAdapter(vocab_size=8))
        with self.assertRaises(ValueError):
            list(engine.generate(Request(prompt=(9,))))


if __name__ == "__main__":
    unittest.main()