"""LLM clients: Ollama (local models), a response cache, a scripted client for tests, and a rule-based stub.

Every client returns an ``LLMResult`` and never raises for model or transport failures: the error is
recorded on the result, so the service and the evaluation can count it.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class OllamaClient:
    """Ollama ``/api/chat`` with temperature 0, a fixed seed, reasoning off, optional JSON-schema output."""

    def __init__(self, model: str, base_url: str = config.OLLAMA_BASE_URL, num_ctx: int = 4096,
                 timeout: float = 300.0, seed: int = 0, temperature: float = 0.0, keep_alive: str = "30m"):
        self.model, self.base_url, self.num_ctx, self.timeout = model, base_url.rstrip("/"), num_ctx, timeout
        self.seed, self.temperature, self.keep_alive = seed, temperature, keep_alive
        self.name = model

    def options(self, max_tokens: int) -> dict:
        return {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                "num_predict": max_tokens}

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 512) -> LLMResult:
        payload = {"model": self.model, "messages": messages, "stream": False, "think": False,
                   "options": self.options(max_tokens), "keep_alive": self.keep_alive}
        if schema is not None:
            payload["format"] = schema
        t0 = time.perf_counter()
        try:
            out = self._post("/api/chat", payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            detail = exc.read().decode("utf-8", "replace")[:200] if isinstance(exc, urllib.error.HTTPError) else ""
            return LLMResult("", self.model, latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"{type(exc).__name__}: {exc} {detail}".strip())
        return LLMResult(text=(out.get("message") or {}).get("content", ""), model=self.model,
                         prompt_tokens=int(out.get("prompt_eval_count") or 0),
                         completion_tokens=int(out.get("eval_count") or 0),
                         latency_ms=(time.perf_counter() - t0) * 1000)

    def unload(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0}, timeout=60)
        except (urllib.error.URLError, OSError, ValueError):
            pass

    def digest(self) -> str | None:
        try:
            with urllib.request.urlopen(self.base_url + "/api/tags", timeout=10) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        for m in tags.get("models", []):
            if self.model in (m.get("name"), m.get("model")):
                return m.get("digest")
        return None


# ------------------------------------------------------------------------------------------------ cache
def cache_key(model: str, messages: list[dict], schema: dict | None, options: dict) -> str:
    blob = json.dumps({"model": model, "messages": messages, "schema": schema, "options": options},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Exact-match response cache in SQLite. Only successful replies are stored.

    The key covers the model, every message (so per-user memory in a prompt makes the key per-user),
    the output schema and the decoding options.
    """

    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.execute("create table if not exists responses (key text primary key, model text, text text, "
                         "prompt_tokens int, completion_tokens int, latency_ms real)")
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple | None:
        with self.lock:
            row = self.con.execute("select text, prompt_tokens, completion_tokens, latency_ms from responses "
                                   "where key = ?", (key,)).fetchone()
            if row is None:
                self.misses += 1
            else:
                self.hits += 1
            return row

    def put(self, key: str, result: LLMResult) -> None:
        if not result.ok:
            return
        with self.lock:
            self.con.execute("insert or replace into responses values (?, ?, ?, ?, ?, ?)",
                             (key, result.model, result.text, result.prompt_tokens, result.completion_tokens,
                              result.latency_ms))
            self.con.commit()

    def size(self) -> int:
        with self.lock:
            return self.con.execute("select count(*) from responses").fetchone()[0]


class CachedLLM:
    """Wraps a client: an exact repeat of (model, messages, schema, options) is served from the cache.
    A served reply reports ``cached=True``, its lookup time as latency, and zero tokens computed."""

    def __init__(self, inner, cache: ResponseCache):
        self.inner, self.cache = inner, cache
        self.name = inner.name

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 512) -> LLMResult:
        opts = self.inner.options(max_tokens) if hasattr(self.inner, "options") else {"max_tokens": max_tokens}
        key = cache_key(self.inner.name, messages, schema, opts)
        t0 = time.perf_counter()
        row = self.cache.get(key)
        if row is not None:
            return LLMResult(text=row[0], model=self.inner.name, prompt_tokens=0, completion_tokens=0,
                             latency_ms=(time.perf_counter() - t0) * 1000, cached=True)
        result = self.inner.chat(messages, schema=schema, max_tokens=max_tokens)
        self.cache.put(key, result)
        return result


# ------------------------------------------------------------------------------------------------ test doubles
class ScriptedLLM:
    """Returns the given replies in order (strings, or callables of the messages). Records every call."""

    def __init__(self, replies: list[str | Callable[[list[dict]], str]], name: str = "scripted",
                 prompt_tokens: int = 10, completion_tokens: int = 5):
        self.replies = list(replies)
        self.name = name
        self.calls: list[list[dict]] = []
        self.schemas: list[dict | None] = []
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens

    def options(self, max_tokens: int) -> dict:
        return {"max_tokens": max_tokens}

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 512) -> LLMResult:
        self.calls.append([dict(m) for m in messages])
        self.schemas.append(schema)
        if not self.replies:
            return LLMResult("", self.name, error="ScriptedLLM: no reply left")
        reply = self.replies.pop(0)
        text = reply(messages) if callable(reply) else reply
        return LLMResult(text, self.name, self.prompt_tokens, self.completion_tokens, latency_ms=1.0)

    def prompt_text(self) -> str:
        return "\n".join(m["content"] for call in self.calls for m in call)


class StubLLM:
    """Deterministic rule-based stand-in for a model, used offline (CI, Docker demo) and as a baseline row.
    It is not a language model: it copies sentences selected by word overlap and regular expressions."""

    def __init__(self, name: str = "rules-stub"):
        self.name = name

    def options(self, max_tokens: int) -> dict:
        return {"max_tokens": max_tokens}

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 512) -> LLMResult:
        from . import stub_rules

        t0 = time.perf_counter()
        system = messages[0]["content"] if messages else ""
        text = stub_rules.respond(system, messages)
        return LLMResult(text, self.name, prompt_tokens=sum(len(m["content"]) // 4 for m in messages),
                         completion_tokens=len(text) // 4, latency_ms=(time.perf_counter() - t0) * 1000)


def make_llm(backend: str | None = None, model: str | None = None, cache: ResponseCache | None = None):
    backend = backend or config.LLM_BACKEND
    inner = StubLLM() if backend == "stub" else OllamaClient(model or config.DEFAULT_MODEL)
    return CachedLLM(inner, cache) if cache is not None else inner


JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_json_reply(text: str) -> dict | None:
    """Parse a JSON object from a reply, tolerating a Markdown fence or text around the object."""
    text = (text or "").strip()
    for candidate in (text, *(m.group(0) for m in [JSON_BLOCK.search(text)] if m)):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None
