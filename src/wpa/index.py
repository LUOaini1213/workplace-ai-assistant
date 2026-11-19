"""Chunking, the local index (chunks + vectors) and hybrid retrieval (BM25 + dense, fused by RRF)."""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .corpus import Message
from .embed import HashingEmbedder, load_embedder
from .text import tokenize


@dataclass
class Chunk:
    cid: str
    uid: str
    thread: str
    date: str
    sender: str
    subject: str
    text: str

    def header(self) -> str:
        return f"{self.date[:10]} | {self.sender} | {self.subject}"


def chunk_message(m: Message, max_words: int = 160, overlap: int = 40) -> list[Chunk]:
    """Split a message into overlapping word windows; an empty body still yields one chunk (its subject)."""
    words = m.text.split()
    step = max(1, max_words - overlap)
    starts = list(range(0, max(1, len(words) - overlap), step)) if len(words) > max_words else [0]
    out = []
    for k, s in enumerate(starts):
        out.append(Chunk(cid=f"{m.uid}#{k}", uid=m.uid, thread=m.thread, date=m.date, sender=m.sender,
                         subject=m.subject, text=" ".join(words[s:s + max_words])))
    return out


class BM25:
    """Okapi BM25 over pre-tokenised documents (k1=1.2, b=0.75), with an inverted index.

    Each distinct query term counts once; idf = ln(1 + (N - n + 0.5) / (n + 0.5)).
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1.0 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, tf in Counter(d).items():
                self.postings[t].append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        if not self.n:
            return s
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                norm = self.k1 * (1.0 - self.b + self.b * self.dl[i] / self.avgdl)
                s[i] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return s


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal-rank fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1.
    Ties keep the order of first appearance."""
    agg: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            agg[i] = agg.get(i, 0.0) + 1.0 / (k + rank)
    order = {i: n for n, i in enumerate(dict.fromkeys(i for r in rankings for i in r))}
    return sorted(agg.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def top_k(scores: np.ndarray, k: int) -> list[int]:
    """Indices of the k highest positive scores, highest first; equal scores keep index order."""
    idx = [int(i) for i in np.argsort(-scores, kind="stable")[:k]]
    return [i for i in idx if scores[i] > 0]


MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
               "october", "november", "december"]
MONTH_SCOPE = re.compile(r"\b(" + "|".join(MONTH_NAMES) + r")\s+(20\d\d)\b", re.I)


def time_scope(query: str) -> str | None:
    """'YYYY-MM' when the question names exactly one month and year ("in June 2024"), else None."""
    found = {(m.group(2), MONTH_NAMES.index(m.group(1).lower()) + 1) for m in MONTH_SCOPE.finditer(query)}
    if len(found) != 1:
        return None
    year, month = found.pop()
    return f"{year}-{month:02d}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_sim: float
    bm25_score: float
    bm25_rank: int | None
    dense_rank: int | None


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder, messages: list[Message] | None = None):
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.embedder = embedder
        self.bm25 = BM25([tokenize(c.subject + " " + c.text) for c in chunks])
        self.messages = {m.uid: m for m in (messages or [])}
        self.threads: dict[str, list[str]] = defaultdict(list)
        for m in sorted(self.messages.values(), key=lambda x: (x.date, x.uid)):
            self.threads[m.thread].append(m.uid)

    @classmethod
    def from_messages(cls, messages: list[Message], embedder=None, max_words: int = 160) -> "Index":
        embedder = embedder or HashingEmbedder()
        chunks = [c for m in messages for c in chunk_message(m, max_words=max_words)]
        vectors = embedder.embed([c.subject + "\n" + c.text for c in chunks]) if chunks else np.zeros((0, 1))
        return cls(chunks, vectors, embedder, messages)

    def save(self, folder: Path, meta: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        with open(folder / "messages.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for m in self.messages.values():
                row = {k: v for k, v in m.to_json().items() if k not in ("body", "sender_addr", "sender_name")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                          newline="\n")

    @classmethod
    def load(cls, folder: Path, embedder=None) -> "Index":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**json.loads(line)) for line in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        messages = []
        for line in (folder / "messages.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            messages.append(Message(body="", sender_addr="", sender_name="", **row))
        if embedder is None:
            embedder = load_embedder("bge" if meta["embedder"].startswith("BAAI") else "hashing")
        if getattr(embedder, "name", "") != meta["embedder"]:
            raise ValueError(f"index was built with {meta['embedder']}, not {getattr(embedder, 'name', '?')}")
        return cls(chunks, np.load(folder / "vectors.npy"), embedder, messages)

    def thread_messages(self, thread: str) -> list[Message]:
        return [self.messages[u] for u in self.threads.get(thread, [])]


class Retriever:
    """Hybrid retrieval: BM25 and dense candidate lists fused by RRF, or either list alone."""

    def __init__(self, index: Index, candidates: int = 50, rrf_k: int = 60):
        self.index, self.candidates, self.rrf_k = index, candidates, rrf_k

    def search(self, query: str, k: int = 6, mode: str = "hybrid", use_time_scope: bool = False) -> list[Hit]:
        """Top-k chunks. ``use_time_scope`` keeps only chunks sent in a month the query names; it is off by
        default because a message announcing an event is often sent the month before (results/retrieval.json)."""
        ix = self.index
        if not ix.chunks:
            return []
        bm = ix.bm25.scores(query)
        qv = ix.embedder.embed([query], query=True)[0]
        sims = ix.vectors @ qv
        scope = time_scope(query) if use_time_scope else None
        allowed = np.array([c.date.startswith(scope) for c in ix.chunks]) if scope else None
        if allowed is not None and allowed.any():
            # Restrict both candidate lists to the named month before taking the top candidates.
            bm = np.where(allowed, bm, 0.0)
            sims_rank = np.where(allowed, sims, -np.inf)
        else:
            sims_rank = sims
        bm_list = top_k(bm, self.candidates)
        dense_list = [int(i) for i in np.argsort(-sims_rank, kind="stable")[:self.candidates]
                      if np.isfinite(sims_rank[i])]
        if mode == "bm25":
            fused = [(i, float(bm[i])) for i in bm_list]
        elif mode == "dense":
            fused = [(i, float(sims[i])) for i in dense_list]
        elif mode == "hybrid":
            fused = rrf([bm_list, dense_list], k=self.rrf_k)
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        bm_rank = {i: r for r, i in enumerate(bm_list, 1)}
        dn_rank = {i: r for r, i in enumerate(dense_list, 1)}
        return [Hit(ix.chunks[i], s, float(sims[i]), float(bm[i]), bm_rank.get(i), dn_rank.get(i))
                for i, s in fused[:k]]


def build_index(raw_dir: Path, index_dir: Path, embedder_kind: str = "auto", corpus: str = "apache") -> dict:
    from .corpus import load_corpus
    from .demo import load_demo

    t0 = time.perf_counter()
    messages = load_corpus(raw_dir) if corpus == "apache" else load_demo()
    embedder = load_embedder(embedder_kind)
    ix = Index.from_messages(messages, embedder)
    meta = {"corpus": corpus, "embedder": embedder.name, "dim": int(ix.vectors.shape[1]),
            "n_messages": len(messages), "n_chunks": len(ix.chunks), "n_threads": len(ix.threads),
            "build_seconds": round(time.perf_counter() - t0, 1)}
    ix.save(index_dir, meta)
    return meta
