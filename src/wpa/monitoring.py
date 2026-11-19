"""Latency, token, error and cache metrics per model and operation.

Percentiles use the nearest-rank definition: the p-th percentile of n sorted values is the value at
position ceil(p / 100 * n) (1-based), so every reported percentile is an observed value.
"""
from __future__ import annotations

import math
import threading
from collections import deque

from .llm import LLMResult


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(s)))
    return s[rank - 1]


def summarise_calls(rows: list[dict]) -> dict:
    lat = [r["latency_ms"] for r in rows if r["error"] is None]
    computed = [r for r in rows if r["error"] is None and not r["cached"]]
    n = len(rows)
    return {
        "calls": n,
        "errors": sum(r["error"] is not None for r in rows),
        "error_rate": (sum(r["error"] is not None for r in rows) / n) if n else 0.0,
        "cache_hits": sum(r["cached"] for r in rows),
        "cache_hit_rate": (sum(r["cached"] for r in rows) / n) if n else 0.0,
        "latency_ms_p50": percentile(lat, 50),
        "latency_ms_p95": percentile(lat, 95),
        "prompt_tokens": sum(r["prompt_tokens"] for r in computed),
        "completion_tokens": sum(r["completion_tokens"] for r in computed),
    }


class Metrics:
    def __init__(self, max_records: int = 20000):
        self.rows: deque = deque(maxlen=max_records)
        self.lock = threading.Lock()

    def record(self, op: str, result: LLMResult) -> None:
        with self.lock:
            self.rows.append({"op": op, "model": result.model, "latency_ms": result.latency_ms,
                              "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                              "cached": result.cached, "error": result.error})

    def summary(self) -> dict:
        with self.lock:
            rows = list(self.rows)
        by_model: dict[str, list[dict]] = {}
        by_op: dict[str, list[dict]] = {}
        for r in rows:
            by_model.setdefault(r["model"], []).append(r)
            by_op.setdefault(r["op"], []).append(r)
        return {"total": summarise_calls(rows),
                "models": {k: summarise_calls(v) for k, v in sorted(by_model.items())},
                "operations": {k: summarise_calls(v) for k, v in sorted(by_op.items())}}
