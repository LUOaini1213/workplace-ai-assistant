"""Thread understanding: summary, decisions and action items with message-level evidence.

The model sees the thread with messages labelled M1..Mn and returns JSON (constrained by a schema where the
backend supports it). Items whose evidence labels are not messages of the thread are dropped; owners who
are not participants of the thread become "unassigned" and are reported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import jsonschema

from .corpus import Message, participants
from .llm import LLMResult, parse_json_reply
from .prompts import DIGEST_SCHEMA, DIGEST_SYSTEM
from .text import truncate_words, word_count

LABEL = re.compile(r"(?<!\w)M(\d+)\b")
BARE = re.compile(r"^\s*\[?(\d+)\]?\s*$")


@dataclass
class Digest:
    thread: str
    status: str                                   # ok | invalid_json | error
    summary: str = ""
    decisions: list[dict] = field(default_factory=list)
    action_items: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    omitted_messages: int = 0
    calls: list[LLMResult] = field(default_factory=list)

    def public(self) -> dict:
        return {"thread": self.thread, "status": self.status, "summary": self.summary,
                "decisions": self.decisions, "action_items": self.action_items, "dropped": self.dropped,
                "omitted_messages": self.omitted_messages}


def thread_prompt(messages: list[Message], max_words_per_message: int = 150, max_total_words: int = 2000
                  ) -> tuple[str, dict[str, str], int]:
    """Render the thread as [M1]..[Mn]; over budget, keep M1 and the latest messages, mark the gap."""
    labels = {f"M{i}": m.uid for i, m in enumerate(messages, 1)}
    blocks = [f"[M{i}] {m.date[:10]} | {m.sender} | {m.subject}\n{truncate_words(m.text, max_words_per_message)}"
              for i, m in enumerate(messages, 1)]
    keep = list(range(len(blocks)))
    if sum(word_count(b) for b in blocks) > max_total_words and len(blocks) > 2:
        budget = max_total_words - word_count(blocks[0])
        tail: list[int] = []
        for i in range(len(blocks) - 1, 0, -1):
            if word_count(blocks[i]) > budget:
                break
            budget -= word_count(blocks[i])
            tail.append(i)
        keep = [0] + sorted(tail)
    omitted = len(blocks) - len(keep)
    parts, prev = [], -1
    for i in keep:
        if i != prev + 1:
            parts.append(f"[... {i - prev - 1} messages omitted ...]")
        parts.append(blocks[i])
        prev = i
    who = ", ".join(participants(messages))
    return f"Participants: {who}\n\n" + "\n\n".join(parts), labels, omitted


def _evidence(raw, labels: dict[str, str]) -> list[str]:
    """Message ids for the labels an item cites. Accepts "M3", "[M3]", "3", "M1, M4", and a copied header
    line such as "[M21] 2024-03-31 | P-1a2b3c | subject"; labels outside the thread are ignored."""
    out = []
    for item in raw if isinstance(raw, list) else [raw]:
        text = str(item)
        bare = BARE.match(text)
        for n in ([bare.group(1)] if bare else LABEL.findall(text)):
            uid = labels.get(f"M{int(n)}")
            if uid and uid not in out:
                out.append(uid)
    return out


class DigestPipeline:
    def __init__(self, llm, max_words_per_message: int = 150, max_total_words: int = 2000,
                 max_summary_words: int = 120, max_tokens: int = 700):
        self.llm = llm
        self.max_words_per_message, self.max_total_words = max_words_per_message, max_total_words
        self.max_summary_words, self.max_tokens = max_summary_words, max_tokens

    def run(self, thread: str, messages: list[Message]) -> Digest:
        text, labels, omitted = thread_prompt(messages, self.max_words_per_message, self.max_total_words)
        chat = [{"role": "system", "content": DIGEST_SYSTEM}, {"role": "user", "content": text}]
        d = Digest(thread, "error", omitted_messages=omitted)
        result = self.llm.chat(chat, schema=DIGEST_SCHEMA, max_tokens=self.max_tokens)
        d.calls.append(result)
        obj = parse_json_reply(result.text) if result.ok else None
        if result.ok and obj is None:
            chat += [{"role": "assistant", "content": result.text},
                     {"role": "user", "content": "That was not valid JSON. Return only the JSON object."}]
            result = self.llm.chat(chat, schema=DIGEST_SCHEMA, max_tokens=self.max_tokens)
            d.calls.append(result)
            obj = parse_json_reply(result.text) if result.ok else None
        if not result.ok:
            return d
        if obj is None:
            d.status = "invalid_json"
            return d
        d.status = "ok"
        if not jsonschema.Draft202012Validator(DIGEST_SCHEMA).is_valid(obj):
            d.dropped.append({"reason": "reply does not match the schema; valid parts kept"})
        summary = obj.get("summary") if isinstance(obj.get("summary"), str) else ""
        d.summary = truncate_words(summary, self.max_summary_words) if word_count(summary) > self.max_summary_words \
            else summary.strip()
        people = set(participants(messages))
        for item in obj.get("decisions") or []:
            if not isinstance(item, dict) or not str(item.get("text", "")).strip():
                continue
            ev = _evidence(item.get("evidence", []), labels)
            if not ev:
                d.dropped.append({"kind": "decision", "reason": "no valid evidence", "text": str(item.get("text"))[:80],
                                  "evidence": str(item.get("evidence"))[:60]})
                continue
            d.decisions.append({"text": str(item["text"]).strip(), "evidence": ev})
        for item in obj.get("action_items") or []:
            if not isinstance(item, dict) or not str(item.get("task", "")).strip():
                continue
            ev = _evidence(item.get("evidence", []), labels)
            if not ev:
                d.dropped.append({"kind": "action_item", "reason": "no valid evidence",
                                  "text": str(item.get("task"))[:80], "evidence": str(item.get("evidence"))[:60]})
                continue
            owner = str(item.get("owner", "unassigned")).strip()
            if owner.upper().startswith("P-"):
                owner = "P-" + owner[2:].lower()
            if owner != "unassigned" and owner not in people:
                d.dropped.append({"kind": "owner", "reason": "owner is not a participant", "owner": owner[:40]})
                owner = "unassigned"
            d.action_items.append({"task": str(item["task"]).strip(), "owner": owner, "evidence": ev})
        return d
