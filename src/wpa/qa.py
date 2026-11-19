"""Workplace knowledge Q&A with citations and refusal.

An answer is shown only if it cites at least one supplied source, cites no source that was not supplied,
and every number it states appears in the sources it cites. Otherwise it is withheld. The pipeline refuses
without calling the model when the best retrieved passage is below the similarity threshold, and when the
model replies NOT_FOUND.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .index import Hit, Retriever
from .llm import LLMResult
from .prompts import QA_SYSTEM
from .text import numbers

CITATION_GROUP = re.compile(r"\[\s*((?:S\d+\s*[,;]?\s*)+)\]")
LABEL = re.compile(r"S(\d+)")
PSEUDONYM = re.compile(r"\bP-[0-9a-f]{6}\b")      # people ids are not numbers, even when all six are digits


def citation_labels(text: str) -> list[int]:
    """Source numbers cited as [S2], [S1][S3] or [S1, S3], in order of first appearance."""
    out: list[int] = []
    for group in CITATION_GROUP.finditer(text):
        for n in LABEL.findall(group.group(1)):
            if int(n) not in out:
                out.append(int(n))
    return out


def strip_citations(text: str) -> str:
    return CITATION_GROUP.sub(" ", text)


def norm_number(tok: str) -> str:
    return str(int(tok)) if tok.isdigit() else tok


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    have = {norm_number(n) for n in numbers(PSEUDONYM.sub(" ", evidence))}
    said = {norm_number(n) for n in numbers(PSEUDONYM.sub(" ", strip_citations(answer)))}
    return sorted(said - have)


def is_not_found(reply: str) -> bool:
    """The model says the sources lack the answer (NOT_FOUND anywhere, as small models often append it)."""
    return "NOT_FOUND" in reply.upper().replace("NOT FOUND", "NOT_FOUND")


@dataclass
class Answer:
    status: str                      # answered | refused | withheld | error
    text: str | None
    citations: list[str] = field(default_factory=list)       # cited message uids, in order
    sources: list[dict] = field(default_factory=list)
    reason: str | None = None
    top_sim: float | None = None
    calls: list[LLMResult] = field(default_factory=list)
    draft: str | None = None                                   # the model reply, kept for evaluation

    def public(self) -> dict:
        return {"status": self.status, "answer": self.text if self.status == "answered" else None,
                "reason": self.reason, "citations": self.citations,
                "sources": [{k: s[k] for k in ("label", "message", "thread", "date", "sender")} for s in self.sources]}


def format_sources(hits: list[Hit]) -> str:
    blocks = [f"[S{n}] {h.chunk.header()}\n{h.chunk.text}" for n, h in enumerate(hits, 1)]
    return "SOURCES:\n" + "\n\n".join(blocks)


class QAPipeline:
    def __init__(self, retriever: Retriever, llm, k: int = 6, min_sim: float = 0.0, mode: str = "hybrid",
                 retry_missing_citation: bool = True, max_tokens: int = 300):
        self.retriever, self.llm, self.k, self.min_sim, self.mode = retriever, llm, k, min_sim, mode
        self.retry_missing_citation, self.max_tokens = retry_missing_citation, max_tokens

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question, k=self.k, mode=self.mode)
        sources = [{"label": f"S{n}", "chunk": h.chunk.cid, "message": h.chunk.uid, "thread": h.chunk.thread,
                    "date": h.chunk.date[:10], "sender": h.chunk.sender, "dense_sim": round(h.dense_sim, 4)}
                   for n, h in enumerate(hits, 1)]
        top = max((h.dense_sim for h in hits), default=None)
        if not hits or top is None or top < self.min_sim:
            return Answer("refused", None, sources=sources, top_sim=top,
                          reason="no passage is similar enough to the question")
        messages = [{"role": "system", "content": QA_SYSTEM},
                    {"role": "user", "content": f"{format_sources(hits)}\n\nQUESTION: {question}"}]
        ans = Answer("error", None, sources=sources, top_sim=top)
        result = self.llm.chat(messages, max_tokens=self.max_tokens)
        ans.calls.append(result)
        if result.ok and not is_not_found(result.text) and not citation_labels(result.text) \
                and self.retry_missing_citation:
            messages += [{"role": "assistant", "content": result.text},
                         {"role": "user", "content": "Rewrite the answer and cite the sources you used, "
                                                     "for example [S1]. If they do not contain the answer, "
                                                     "reply NOT_FOUND."}]
            result = self.llm.chat(messages, max_tokens=self.max_tokens)
            ans.calls.append(result)
        if not result.ok:
            ans.reason = result.error
            return ans
        reply = result.text.strip()
        ans.draft = reply
        if is_not_found(reply):
            ans.status, ans.reason = "refused", "the model found no answer in the sources"
            return ans
        labels = citation_labels(reply)
        bad = [n for n in labels if n < 1 or n > len(hits)]
        if bad:
            ans.status, ans.reason = "withheld", f"cites sources that were not supplied: {bad}"
            return ans
        if not labels:
            ans.status, ans.reason = "withheld", "the answer cites no source"
            return ans
        cited = [hits[n - 1] for n in labels]
        evidence = "\n".join(h.chunk.header() + "\n" + h.chunk.text for h in cited)
        missing = unsupported_numbers(reply, evidence)
        if missing:
            ans.status, ans.reason = "withheld", f"numbers not found in the cited sources: {missing}"
            return ans
        ans.status, ans.text = "answered", reply
        ans.citations = list(dict.fromkeys(h.chunk.uid for h in cited))
        return ans
