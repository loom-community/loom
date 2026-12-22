"""Shared helpers for memory-benchmark adapters (Lane A, ablation v3 Stage 0).

Key handling: the sub2api key is read in-process from the CCR config and
placed in LOOM_MODEL_* env vars. It is never printed or written to disk.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

CCR_CONFIG = Path("/home/ubuntu/.claude-code-router/config.json")
MODEL_NAME = "gpt-5.6-sol"


def load_model_env() -> None:
    cfg = json.loads(CCR_CONFIG.read_text())
    prov = next(p for p in cfg["Providers"] if p["name"] == "sub2api")
    base = prov["api_base_url"].rstrip("/")
    if base.endswith("/chat/completions"):  # CCR stores the full endpoint
        base = base[: -len("/chat/completions")]
    os.environ["LOOM_MODEL_BASE_URL"] = base
    os.environ["LOOM_MODEL_API_KEY"] = prov["api_key"]
    os.environ["LOOM_MODEL"] = MODEL_NAME


def make_model(stream: bool = False):
    """OpenAICompatibleModel.from_env() + measurement hardening.

    stream=False by default: the adapter's streaming path does not request
    stream_options.include_usage, so usage may be missing (tokens=0).
    max_retries=0: SDK retries would silently double-spend and corrupt
    token accounting. Both are recorded as measurement config, not LOOM
    behaviour under test. No temperature: adapter exposes none (uncontrolled).
    """
    load_model_env()
    from loom.models import OpenAICompatibleModel

    model = OpenAICompatibleModel.from_env()
    model.stream = stream
    from openai import AsyncOpenAI

    model.client = AsyncOpenAI(
        api_key=model.api_key,
        base_url=model.base_url,
        default_headers={"User-Agent": model.user_agent},
        max_retries=0,
        timeout=300.0,
    )
    return model


# ---------------------------------------------------------------- BM25
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over session documents (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = (sum(len(d) for d in self.docs) / len(self.docs)) if self.docs else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def topk(self, query: str, k: int = 5) -> list[int]:
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i]) or 1
            s = 0.0
            for t in tokenize(query):
                f = tf.get(t, 0)
                if not f:
                    continue
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                )
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [i for _, i in scores[:k]]


# ---------------------------------------------------------------- judge
JUDGE_SYSTEM = "You are a strict grading assistant. Reply with exactly one word: yes or no."


def judge_prompt(question: str, gold: str, response: str, abstention: bool = False) -> str:
    if abstention:
        return (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the response correctly identifies the question as unanswerable or "
            "states that the information is not available. Otherwise, answer no.\n\n"
            f"Question: {question}\n\nExplanation: {gold}\n\nModel Response: {response}\n\n"
            "Does the model response correctly identify the question as unanswerable? Answer yes or no only."
        )
    return (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps "
        "to get the correct answer, answer yes. If the response only contains a subset of the "
        "information required by the answer, answer no.\n\n"
        f"Question: {question}\n\nCorrect Answer: {gold}\n\nModel Response: {response}\n\n"
        "Does the model response contain the correct answer? Answer yes or no only."
    )


async def judge(model, question: str, gold: str, response: str, abstention: bool = False) -> dict:
    """LLM judge with the same gpt-5.6-sol (official LongMemEval judge is gpt-4o;
    official LoCoMo scoring is token-F1/EM -- both deviations recorded)."""
    from loom.core.model import ModelRequest

    req = ModelRequest(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": judge_prompt(question, gold, response, abstention)},
        ],
        [],
    )
    text, tin, tout = "", 0, 0
    async for event in model.complete(req):
        if event.kind == "text" and event.text:
            text += event.text
        tin += event.input_tokens or 0
        tout += event.output_tokens or 0
    verdict = text.strip().lower()
    return {"ok": verdict.startswith("yes"), "raw": text.strip()[:80],
            "tokens_in": tin, "tokens_out": tout}


def token_f1(pred: str, gold: str) -> float:
    p, g = tokenize(pred), tokenize(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def now() -> float:
    return time.time()
