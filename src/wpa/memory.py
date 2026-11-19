"""Conversation memory.

- Short-term: the turns of one session live in the agent graph's checkpointed state (see ``agent.py``),
  under a thread id that contains the user id, so a session id cannot be reused across users.
  ``conversation_window`` picks the newest turns that fit a token budget (LangChain ``trim_messages``) and
  folds the older user turns into one line.
- ``LongTermMemory``: per-user notes in SQLite. Every query is scoped by user id; notes are PII-redacted
  before storage, expire after a time-to-live, and can be deleted one by one, by text, or all at once.
- ``MemoryCommands``: explicit "remember ...", "forget ...", "what do you remember about me" requests.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, trim_messages

from .index import BM25
from .pii import redact
from .text import approx_tokens, tokenize, truncate_words


def count_tokens(messages: list[BaseMessage]) -> int:
    return sum(approx_tokens(str(m.content)) for m in messages)


def conversation_window(history: list[BaseMessage], budget_tokens: int) -> tuple[list[BaseMessage], str]:
    """(newest turns that fit the budget, starting on a user turn; a one-line note of older user turns)."""
    kept = trim_messages(history, max_tokens=budget_tokens, token_counter=count_tokens, strategy="last",
                         start_on="human", include_system=False, allow_partial=False) if history else []
    older = history[:len(history) - len(kept)]
    asked = [truncate_words(str(m.content), 12) for m in older if isinstance(m, HumanMessage)]
    note = truncate_words("Earlier in this conversation the user said: " + " | ".join(asked), 80) if asked else ""
    return list(kept), note


@dataclass
class MemoryItem:
    id: str
    user_id: str
    text: str
    kind: str
    created_at: str
    expires_at: str | None
    redactions: dict

    def public(self) -> dict:
        return {"id": self.id, "text": self.text, "kind": self.kind, "created_at": self.created_at,
                "expires_at": self.expires_at, "redacted": self.redactions}


class LongTermMemory:
    def __init__(self, path: str | Path = ":memory:", clock=None, default_ttl_days: int | None = 180,
                 max_items_per_user: int = 200, inject_all_up_to: int = 8):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.execute("create table if not exists memory (seq integer primary key autoincrement, id text unique, "
                         "user_id text not null, text text not null, kind text, created_at text, expires_at text, "
                         "redactions text)")
        self.con.execute("create index if not exists memory_user on memory (user_id)")
        self.lock = threading.Lock()
        self.clock = clock
        self.default_ttl_days, self.max_items, self.inject_all_up_to = default_ttl_days, max_items_per_user, inject_all_up_to

    def _now(self) -> datetime:
        # Stored as UTC ISO strings, so text comparison in SQL orders them correctly.
        return self.clock.now().astimezone(timezone.utc)

    def add(self, user_id: str, text: str, kind: str = "note", ttl_days: int | None = -1) -> MemoryItem:
        if not user_id:
            raise ValueError("user_id is required")
        red = redact(text.strip())
        now = self._now()
        days = self.default_ttl_days if ttl_days == -1 else ttl_days
        expires = (now + timedelta(days=days)).isoformat() if days is not None else None
        with self.lock:
            seq = self.con.execute("select coalesce(max(seq), 0) + 1 from memory").fetchone()[0]
            item = MemoryItem(f"mem-{seq:05d}", user_id, red.text, kind, now.isoformat(), expires, red.counts)
            self.con.execute("insert into memory (id, user_id, text, kind, created_at, expires_at, redactions) "
                             "values (?, ?, ?, ?, ?, ?, ?)",
                             (item.id, user_id, item.text, kind, item.created_at, expires,
                              ",".join(f"{k}:{v}" for k, v in sorted(red.counts.items()))))
            over = self.con.execute("select id from memory where user_id = ? order by seq desc limit -1 offset ?",
                                    (user_id, self.max_items)).fetchall()
            self.con.executemany("delete from memory where id = ?", over)
            self.con.commit()
        return item

    def items(self, user_id: str) -> list[MemoryItem]:
        now = self._now().isoformat()
        with self.lock:
            rows = self.con.execute("select id, user_id, text, kind, created_at, expires_at, redactions from memory "
                                    "where user_id = ? and (expires_at is null or expires_at > ?) order by seq desc",
                                    (user_id, now)).fetchall()
        return [MemoryItem(r[0], r[1], r[2], r[3], r[4], r[5],
                           dict((p.split(":")[0], int(p.split(":")[1])) for p in r[6].split(",") if p))
                for r in rows]

    def search(self, user_id: str, query: str, k: int = 5) -> list[MemoryItem]:
        """All live notes when the user has few, else the k best by BM25 (notes with no shared word drop)."""
        items = self.items(user_id)
        if len(items) <= self.inject_all_up_to:
            return items
        scores = BM25([tokenize(i.text) for i in items]).scores(query)
        order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
        return [items[i] for i in order if scores[i] > 0][:k]

    def delete(self, user_id: str, item_id: str) -> bool:
        with self.lock:
            cur = self.con.execute("delete from memory where user_id = ? and id = ?", (user_id, item_id))
            self.con.commit()
            return cur.rowcount == 1

    def forget(self, user_id: str, query: str) -> int:
        """Delete the user's notes containing every content word of the query."""
        want = set(tokenize(query))
        if not want:
            return 0
        ids = [i.id for i in self.items(user_id) if want <= set(tokenize(i.text))]
        for item_id in ids:
            self.delete(user_id, item_id)
        return len(ids)

    def delete_all(self, user_id: str) -> int:
        with self.lock:
            cur = self.con.execute("delete from memory where user_id = ?", (user_id,))
            self.con.commit()
            return cur.rowcount

    def purge_expired(self) -> int:
        with self.lock:
            cur = self.con.execute("delete from memory where expires_at is not null and expires_at <= ?",
                                   (self._now().isoformat(),))
            self.con.commit()
            return cur.rowcount


REMEMBER = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?\s+(?P<text>.+?)\s*$", re.I | re.S)
FORGET_ALL = re.compile(r"^\s*(?:please\s+)?forget\s+(?:everything|all)(?:\s+(?:about|you know about)\s+me)?\s*[.!]?\s*$",
                        re.I)
FORGET = re.compile(r"^\s*(?:please\s+)?forget(?:\s+that|\s+about)?\s+(?P<text>.+?)\s*[.!]?\s*$", re.I | re.S)
RECALL = re.compile(r"\bwhat do you (?:remember|know) about me\b", re.I)


@dataclass
class CommandReply:
    kind: str           # saved | forgotten | listed
    text: str
    items: list[dict] = field(default_factory=list)


class MemoryCommands:
    def __init__(self, store: LongTermMemory):
        self.store = store

    def handle(self, user_id: str, message: str) -> CommandReply | None:
        if FORGET_ALL.match(message):
            n = self.store.delete_all(user_id)
            return CommandReply("forgotten", f"Deleted all {n} saved notes.")
        m = REMEMBER.match(message)
        if m:
            item = self.store.add(user_id, m.group("text"))
            note = ""
            if item.redactions:
                note = " I removed " + ", ".join(f"{v} {k.lower()}" for k, v in sorted(item.redactions.items())) \
                       + " before saving."
            return CommandReply("saved", f"Saved: {item.text}.{note}", [item.public()])
        m = FORGET.match(message)
        if m:
            n = self.store.forget(user_id, m.group("text"))
            return CommandReply("forgotten", f"Deleted {n} saved note{'s' if n != 1 else ''}.")
        if RECALL.search(message):
            items = self.store.items(user_id)
            text = "I have no saved notes about you." if not items else \
                "Saved notes: " + "; ".join(i.text for i in items)
            return CommandReply("listed", text, [i.public() for i in items])
        return None
