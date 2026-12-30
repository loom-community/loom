"""Small, explicit adapter boundary with network disabled by default."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class AdapterError(RuntimeError):
    """An adapter could not provide a requested operation."""


class UnsupportedCapability(AdapterError):
    """The selected adapter does not expose the requested scorer operation."""


class NetworkDisabled(UnsupportedCapability):
    """An endpoint call was attempted without explicit network opt-in."""


@dataclass(frozen=True)
class AdapterIdentity:
    """Non-secret identity included in reports."""

    kind: str
    name: str
    model: str | None = None
    endpoint: str | None = None

    def to_dict(self) -> dict[str, str]:
        result = {"kind": self.kind, "name": self.name}
        if self.model is not None:
            result["model"] = self.model
        if self.endpoint is not None:
            result["endpoint"] = _safe_endpoint(self.endpoint)
        return result


@runtime_checkable
class EvalAdapter(Protocol):
    """Only operations required by the three Eval scorer families."""

    identity: AdapterIdentity
    capabilities: frozenset[str]

    def token_logprobs(self, tokens: Sequence[int]) -> Sequence[float]: ...

    def choice_loglikelihood(self, context: str, choice: str) -> float: ...

    def generate(self, prompt: str, *, max_tokens: int, seed: int | None = None) -> str: ...


class LocalCheckpointAdapter:
    """Read the small declared local fixture/checkpoint interchange format.

    This is deliberately not a claim to load an actual trained ``loomia`` .pt
    checkpoint.  Real checkpoint integration remains blocked on the public model
    and tokenizer contract plus a genuine trained ``loomia-mini`` checkpoint.
    """

    FORMAT = "loomia-eval-checkpoint-v1"

    def __init__(self, path: str | Path):
        self._path = Path(path)
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load local checkpoint: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != self.FORMAT:
            raise ValueError(f"unsupported checkpoint format; expected {self.FORMAT}")
        identity = payload.get("identity")
        if not isinstance(identity, dict):
            raise ValueError("checkpoint identity must be an object")
        name = identity.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("checkpoint identity.name must be a non-empty string")
        model = identity.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("checkpoint identity.model must be a string")
        self.identity = AdapterIdentity(kind="local_checkpoint", name=name, model=model)
        self._token_scores = _mapping(payload.get("token_logprobs"))
        self._choice_scores = _mapping(payload.get("choice_loglikelihood"))
        self._generations = _mapping(payload.get("generation"))
        capabilities = set()
        if self._token_scores:
            capabilities.add("token_logprobs")
        if self._choice_scores:
            capabilities.add("choice_loglikelihood")
        if self._generations:
            capabilities.add("generation")
        self.capabilities = frozenset(capabilities)

    def token_logprobs(self, tokens: Sequence[int]) -> list[float]:
        self._require("token_logprobs")
        key = ",".join(str(token) for token in tokens)
        value = self._token_scores.get(key)
        if not isinstance(value, list) or any(not isinstance(item, (int, float)) for item in value):
            raise AdapterError("checkpoint has no log-probability entry for this token sequence")
        return [float(item) for item in value]

    def choice_loglikelihood(self, context: str, choice: str) -> float:
        self._require("choice_loglikelihood")
        value = self._choice_scores.get(f"{context}\x1f{choice}")
        if not isinstance(value, (int, float)):
            raise AdapterError("checkpoint has no log-likelihood entry for this choice")
        return float(value)

    def generate(self, prompt: str, *, max_tokens: int, seed: int | None = None) -> str:
        del seed
        self._require("generation")
        value = self._generations.get(prompt)
        if not isinstance(value, str):
            raise AdapterError("checkpoint has no generation entry for this prompt")
        return value[:max_tokens]

    def _require(self, capability: str) -> None:
        if capability not in self.capabilities:
            raise UnsupportedCapability(f"local checkpoint lacks {capability}")


class OpenAICompatibleAdapter:
    """Narrow completions adapter; every network call requires explicit opt-in."""

    def __init__(
        self,
        endpoint: str,
        *,
        model: str,
        allow_network: bool = False,
        timeout: float = 30.0,
        api_key: str | None = None,
    ):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an http(s) URL")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.endpoint = endpoint
        self.model = model
        self.allow_network = allow_network
        self.timeout = timeout
        self._api_key = api_key
        self.identity = AdapterIdentity(
            kind="openai_compatible_endpoint",
            name=_safe_endpoint(endpoint),
            model=model,
            endpoint=endpoint,
        )
        # The minimal completions contract does not promise token logprobs.
        self.capabilities = frozenset({"generation"})

    def generate(self, prompt: str, *, max_tokens: int, seed: int | None = None) -> str:
        if not self.allow_network:
            raise NetworkDisabled("endpoint calls require allow_network=True")
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        request_body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if seed is not None:
            request_body["seed"] = seed
        headers = {"Content-Type": "application/json"}
        api_key = self._api_key or os.environ.get("OPENAI_API_KEY")
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(request_body, separators=(",", ":")).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdapterError(f"endpoint request failed: {type(exc).__name__}") from exc
        try:
            text = payload["choices"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AdapterError("endpoint response lacks choices[0].text") from exc
        if not isinstance(text, str):
            raise AdapterError("endpoint choices[0].text must be a string")
        return text

    def token_logprobs(self, tokens: Sequence[int]) -> Sequence[float]:
        del tokens
        self._unsupported("token_logprobs")

    def choice_loglikelihood(self, context: str, choice: str) -> float:
        del context, choice
        self._unsupported("choice_loglikelihood")

    def _unsupported(self, operation: str) -> None:
        if not self.allow_network:
            raise NetworkDisabled(f"{operation} is unavailable and network is disabled")
        raise UnsupportedCapability(f"endpoint does not declare {operation}")


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_endpoint(endpoint: str) -> str:
    """Strip URL credentials/query/fragment before identity reaches a report."""
    parsed = urllib.parse.urlsplit(endpoint)
    if not parsed.scheme or not parsed.netloc:
        return endpoint
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urllib.parse.urlunsplit((parsed.scheme, host, parsed.path, "", ""))
