"""HTTP contract for POST /v1/completions, exercised over a real localhost socket."""

from __future__ import annotations

import json
import threading
import unittest
from http.client import HTTPConnection

from loomia_infer.server import make_server

from tests.toy_model import ToyAdapter


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.server = make_server(ToyAdapter(vocab_size=256), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def post(self, payload, path="/v1/completions", headers=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", path, body=json.dumps(payload),
                     headers={"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        body = response.read().decode("utf-8")
        conn.close()
        return response.status, body

    def test_non_stream_completion_reports_text_usage_and_metrics(self):
        status, body = self.post({"prompt": "hi", "max_tokens": 4, "temperature": 0.0, "seed": 3})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["object"], "text_completion")
        self.assertEqual(data["usage"]["prompt_tokens"], 2)
        self.assertEqual(data["usage"]["completion_tokens"], 4)
        self.assertEqual(data["usage"]["total_tokens"], 6)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertIsInstance(data["choices"][0]["text"], str)
        self.assertIn("ttft_seconds", data["metrics"])
        self.assertIn("tpot_seconds", data["metrics"])
        self.assertIn("throughput_tokens_per_second", data["metrics"])

    def test_token_id_prompt_matches_byte_prompt(self):
        status_a, body_a = self.post({"prompt": "hi", "max_tokens": 3, "temperature": 0.0})
        status_b, body_b = self.post({"prompt": [104, 105], "max_tokens": 3, "temperature": 0.0})
        self.assertEqual((status_a, status_b), (200, 200))
        self.assertEqual(json.loads(body_a)["choices"][0]["text"],
                         json.loads(body_b)["choices"][0]["text"])

    def test_streaming_sse_chunks_reassemble_the_non_stream_text(self):
        payload = {"prompt": "hi", "max_tokens": 4, "temperature": 0.0, "seed": 3}
        _, plain = self.post(payload)
        status, body = self.post({**payload, "stream": True})
        self.assertEqual(status, 200)
        lines = [line for line in body.split("\n\n") if line.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        pieces = [json.loads(line[len("data: "):])["choices"][0]["text"] for line in lines[:-1]]
        self.assertEqual("".join(pieces), json.loads(plain)["choices"][0]["text"])

    def test_stop_sequence_reports_finish_reason_stop(self):
        _, plain = self.post({"prompt": "hi", "max_tokens": 4, "temperature": 0.0})
        text = json.loads(plain)["choices"][0]["text"]
        status, body = self.post({"prompt": "hi", "max_tokens": 4, "temperature": 0.0,
                                  "stop": list(text[:1].encode("utf-8"))})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "stop")

    def test_invalid_requests_return_400_without_leaking_headers(self):
        marker = "do-not-echo"
        auth = {"Authorization": "Bearer " + marker}
        for payload in ({"max_tokens": 2}, {"prompt": ""}, {"prompt": "hi", "temperature": -1},
                        {"prompt": "hi", "top_p": 0}, {"prompt": 5}):
            status, body = self.post(payload, headers=auth)
            self.assertEqual(status, 400, payload)
            self.assertIn("error", json.loads(body))
            self.assertNotIn(marker, body)

    def test_unknown_path_and_method_are_rejected(self):
        status, _ = self.post({"prompt": "hi"}, path="/v1/chat/completions")
        self.assertEqual(status, 404)
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/v1/completions")
        response = conn.getresponse()
        response.read()
        conn.close()
        self.assertEqual(response.status, 405)

    def test_concurrent_requests_both_complete(self):
        results = {}

        def call(name):
            results[name] = self.post({"prompt": name, "max_tokens": 3, "temperature": 0.0})

        threads = [threading.Thread(target=call, args=(name,)) for name in ("ab", "cd")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual({status for status, _ in results.values()}, {200})
        self.assertEqual(len(results), 2)

    def test_full_waiting_queue_returns_503(self):
        server = make_server(ToyAdapter(vocab_size=256), port=0, max_waiting=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
            conn.request("POST", "/v1/completions", body=json.dumps({"prompt": "hi"}),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            conn.close()
            self.assertEqual(response.status, 503)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()