"""BM25, reciprocal-rank fusion, chunking and the hybrid retriever. BM25 values are the formula worked by hand."""
import math

import numpy as np
import pytest

from wpa.corpus import Message
from wpa.embed import HashingEmbedder
from wpa.index import BM25, Index, Retriever, chunk_message, rrf, time_scope, top_k
from wpa.text import tokenize


def test_bm25_scores_match_the_formula():
    bm = BM25([tokenize(d) for d in ("release vote passed", "release candidate", "vote")])
    s = bm.scores("passed vote")
    # N = 3, avgdl = 2; idf(n=1) = ln(1 + 2.5/1.5) = ln(8/3), idf(n=2) = ln(1 + 1.5/2.5) = ln(1.6)
    d0 = (math.log(8 / 3) + math.log(1.6)) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 3 / 2))
    d2 = math.log(1.6) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 1 / 2))
    assert s == pytest.approx([d0, 0.0, d2])
    assert s[0] == pytest.approx(1.204465, abs=1e-6) and s[2] == pytest.approx(0.590862, abs=1e-6)


def test_bm25_counts_a_repeated_query_term_once_and_ignores_unknown_terms():
    bm = BM25([tokenize(d) for d in ("release vote passed", "release candidate", "vote")])
    assert list(bm.scores("vote vote")) == list(bm.scores("vote"))
    assert list(bm.scores("nothing here")) == [0.0, 0.0, 0.0]


def test_rrf_order_and_ties():
    fused = rrf([[1, 2, 3], [3, 1]], k=60)
    assert [i for i, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62) and fused[2][1] == pytest.approx(1 / 62)
    assert [i for i, _ in rrf([[5, 6], [6, 5]])] == [5, 6]       # equal scores keep first appearance


def test_top_k_keeps_positive_scores_in_stable_order():
    s = np.array([0.0, 2.0, 2.0, 1.0])
    assert top_k(s, 3) == [1, 2, 3] and top_k(s, 2) == [1, 2] and top_k(np.zeros(3), 3) == []


def test_time_scope_needs_exactly_one_month_and_year():
    assert time_scope("Which chart was released in June 2024?") == "2024-06"
    assert time_scope("between May 2024 and June 2024") is None
    assert time_scope("released in June") is None


def message(n_words: int) -> Message:
    return Message("m1", "1@x", None, [], "2024-01-01T00:00:00Z", "a@x", "A", "subj",
                   body="", thread="t1", sender="P-000000", text=" ".join(f"w{i}" for i in range(n_words)))


def test_chunks_are_overlapping_word_windows():
    chunks = chunk_message(message(400), max_words=160, overlap=40)
    assert [c.cid for c in chunks] == ["m1#0", "m1#1", "m1#2"]
    assert [c.text.split()[0] for c in chunks] == ["w0", "w120", "w240"]
    assert [len(c.text.split()) for c in chunks] == [160, 160, 160]
    assert len(chunk_message(message(100))) == 1
    assert chunk_message(message(0))[0].text == ""


def test_hybrid_retrieval_finds_the_on_call_note(demo_index, demo_messages):
    target = next(m.uid for m in demo_messages if m.subject == "On-call handover notes")
    r = Retriever(demo_index)
    for mode in ("bm25", "dense", "hybrid"):
        hits = r.search("When does the on-call rotation change?", k=3, mode=mode)
        assert hits[0].chunk.uid == target, mode
    with pytest.raises(ValueError):
        r.search("x", mode="nope")


def test_time_scope_restricts_and_falls_back(demo_index):
    r = Retriever(demo_index)
    assert r.search("release vote in March 2025", k=3, use_time_scope=True)       # no chunk that month: no filter
    hits = r.search("weekly sync in November 2026", k=8, use_time_scope=True)
    assert hits and all(h.chunk.date.startswith("2026-11") for h in hits)


def test_index_round_trip(tmp_path, demo_messages):
    ix = Index.from_messages(demo_messages, HashingEmbedder())
    ix.save(tmp_path, {"embedder": ix.embedder.name})
    back = Index.load(tmp_path, HashingEmbedder())
    assert [c.cid for c in back.chunks] == [c.cid for c in ix.chunks]
    assert np.allclose(back.vectors, ix.vectors)
    assert back.threads == ix.threads
    class Other(HashingEmbedder):
        name = "other"
    with pytest.raises(ValueError):                    # vectors from another embedder are refused
        Index.load(tmp_path, Other())
