"""Response cache, JSON reply parsing, the Ollama client's error handling, and latency percentiles."""
import pytest

from wpa.llm import CachedLLM, LLMResult, OllamaClient, ResponseCache, ScriptedLLM, cache_key, parse_json_reply
from wpa.monitoring import Metrics, percentile, summarise_calls

MSG = [{"role": "user", "content": "hi"}]


def test_cache_key_covers_model_messages_schema_and_options():
    base = cache_key("m", MSG, None, {"t": 0})
    assert base == cache_key("m", [{"content": "hi", "role": "user"}], None, {"t": 0})   # key order irrelevant
    others = {cache_key("n", MSG, None, {"t": 0}), cache_key("m", [{"role": "user", "content": "hi!"}], None, {"t": 0}),
              cache_key("m", MSG, {"type": "object"}, {"t": 0}), cache_key("m", MSG, None, {"t": 1})}
    assert base not in others and len(others) == 4


def test_cached_llm_serves_exact_repeats_only():
    inner = ScriptedLLM(["first", "second"], prompt_tokens=10, completion_tokens=5)
    llm = CachedLLM(inner, ResponseCache())
    a = llm.chat(MSG)
    b = llm.chat(MSG)
    c = llm.chat([{"role": "user", "content": "other"}])
    assert (a.text, a.cached, a.prompt_tokens) == ("first", False, 10)
    assert (b.text, b.cached, b.prompt_tokens, b.completion_tokens) == ("first", True, 0, 0)
    assert (c.text, c.cached) == ("second", False)
    assert len(inner.calls) == 2 and (llm.cache.hits, llm.cache.misses) == (1, 2) and llm.cache.size() == 2


def test_failed_replies_are_not_cached():
    inner = ScriptedLLM([], name="m")
    llm = CachedLLM(inner, ResponseCache())
    assert llm.chat(MSG).error and llm.chat(MSG).error and llm.cache.size() == 0 and len(inner.calls) == 2


def test_cache_persists_in_sqlite(tmp_path):
    path = tmp_path / "c.sqlite"
    CachedLLM(ScriptedLLM(["saved"]), ResponseCache(path)).chat(MSG)
    again = CachedLLM(ScriptedLLM([]), ResponseCache(path)).chat(MSG)
    assert (again.text, again.cached) == ("saved", True)


def test_parse_json_reply():
    assert parse_json_reply('{"a": 1}') == {"a": 1}
    assert parse_json_reply('Sure!\n```json\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    assert parse_json_reply("[1, 2]") is None and parse_json_reply("no json") is None and parse_json_reply("") is None


@pytest.mark.allow_network_attempt
def test_unreachable_ollama_returns_an_error_result():
    r = OllamaClient("m", base_url="http://127.0.0.1:9").chat(MSG)          # sockets are blocked in tests
    assert not r.ok and r.text == "" and r.model == "m"


def test_nearest_rank_percentiles():
    vals = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(vals, 50) == 50 and percentile(vals, 95) == 100 and percentile(vals, 90) == 90
    assert percentile([7], 95) == 7 and percentile([], 50) is None
    assert percentile([3, 1, 2], 50) == 2                 # rank ceil(1.5) = 2 of the sorted values
    assert percentile([5, 4, 3, 2, 1], 50) == 3           # rank ceil(2.5) = 3, not 2
    assert percentile(list(range(1, 8)), 90) == 7         # rank ceil(6.3) = 7, not 6


def test_metrics_summary_per_model_and_operation():
    m = Metrics()
    m.record("qa", LLMResult("x", "a", 100, 10, latency_ms=200.0))
    m.record("qa", LLMResult("x", "a", 0, 0, latency_ms=1.0, cached=True))
    m.record("agent", LLMResult("", "b", 0, 0, latency_ms=50.0, error="boom"))
    s = m.summary()
    assert s["models"]["a"] == {"calls": 2, "errors": 0, "error_rate": 0.0, "cache_hits": 1, "cache_hit_rate": 0.5,
                                "latency_ms_p50": 1.0, "latency_ms_p95": 200.0, "prompt_tokens": 100,
                                "completion_tokens": 10}
    assert s["models"]["b"]["error_rate"] == 1.0 and s["models"]["b"]["latency_ms_p50"] is None
    assert s["operations"]["qa"]["calls"] == 2 and s["total"]["calls"] == 3
    assert summarise_calls([])["error_rate"] == 0.0


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_scripted_llm_records_schema(value):
    llm = ScriptedLLM(["ok"])
    llm.chat(MSG, schema={"v": value})
    assert llm.schemas == [{"v": value}]
