"""Generator backends behind one interface (ADR-0010).

Every backend has ``generate(batch_messages, max_new_tokens) -> (texts, token_counts)``, the
signature of ``HFGenerator`` in ``vi_rag_agent.generation`` (the ``hf`` backend, P1).
``OllamaGenerator`` calls a local Ollama server with the settings fixed in
docs/protocols/m6_serving.md. ``FakeGenerator`` is for tests and CI only.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Protocol

from ..generation import MAX_NEW_TOKENS

_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


class Generator(Protocol):
    def generate(
        self, batch_messages: list[list[dict]], max_new_tokens: int = MAX_NEW_TOKENS
    ) -> tuple[list[str], list[int]]: ...


def strip_think(text: str) -> tuple[str, bool]:
    """Remove ``<think>`` blocks (and an unclosed trailing one); report if any was found."""
    cleaned, n = _THINK.subn("", text)
    found = n > 0
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
        found = True
    return cleaned.strip(), found


class FakeGenerator:
    """Deterministic test answers: ``answer_fn(messages)`` or the first words of passage [1]."""

    def __init__(self, answer_fn: Callable[[list[dict]], str] | None = None):
        self.answer_fn = answer_fn or _first_words
        self.calls = 0

    def generate(
        self, batch_messages: list[list[dict]], max_new_tokens: int = MAX_NEW_TOKENS
    ) -> tuple[list[str], list[int]]:
        self.calls += len(batch_messages)
        texts = [self.answer_fn(m) for m in batch_messages]
        return texts, [len(t.split()) for t in texts]


def _first_words(messages: list[dict]) -> str:
    user = messages[-1]["content"]
    match = re.search(r"\[1\] (.+)", user)
    return " ".join(match.group(1).split()[:3]) if match else "không có câu trả lời"


class OllamaError(RuntimeError):
    pass


class OllamaGenerator:
    """Chat completions from an Ollama server, one request at a time, thinking disabled."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 4096,
        seed: int = 0,
        timeout_s: float = 300.0,
        opener: Callable | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.seed = seed
        self.timeout_s = timeout_s
        self._open = opener or urllib.request.urlopen
        self.think_leaks = 0

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with self._open(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise OllamaError(f"Ollama {path} returned HTTP {e.code}: {body}") from e
        except urllib.error.URLError as e:
            raise OllamaError(f"cannot reach Ollama at {self.base_url}: {e.reason}") from e

    def chat_payload(self, messages: list[dict], max_new_tokens: int) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "60m",
            "options": {
                "temperature": 0,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": max_new_tokens,
            },
        }

    def generate(
        self, batch_messages: list[list[dict]], max_new_tokens: int = MAX_NEW_TOKENS
    ) -> tuple[list[str], list[int]]:
        texts, counts = [], []
        for messages in batch_messages:
            out = self._request("/api/chat", self.chat_payload(messages, max_new_tokens))
            text, leaked = strip_think(out.get("message", {}).get("content", ""))
            self.think_leaks += int(leaked)
            texts.append(text)
            counts.append(int(out.get("eval_count", 0)))
        return texts, counts

    def digest(self) -> str | None:
        """Digest of ``self.model`` from ``/api/tags`` (None if the model is not pulled)."""
        for m in self._request("/api/tags").get("models", []):
            if m.get("name") == self.model or m.get("model") == self.model:
                return m.get("digest")
        return None

    def size_vram(self) -> int | None:
        """Bytes of GPU memory the loaded model uses, from ``/api/ps`` (None if not loaded)."""
        for m in self._request("/api/ps").get("models", []):
            if m.get("name") == self.model or m.get("model") == self.model:
                return int(m.get("size_vram", 0))
        return None

    def version(self) -> str | None:
        return self._request("/api/version").get("version")
