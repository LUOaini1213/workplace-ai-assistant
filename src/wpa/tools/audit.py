"""Append-only audit log with a hash chain.

Every entry stores the SHA-256 of the previous entry, so editing, deleting or reordering a stored row is
detected by ``verify()``. String values are PII-redacted before they are written.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from ..pii import redact_text

GENESIS = "0" * 64


def _redact(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def entry_hash(prev: str, body: dict) -> str:
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path = ":memory:", clock=None):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.execute("create table if not exists audit (seq integer primary key, ts text, user_id text, "
                         "event text, tool text, action_id text, detail text, prev text, hash text)")
        self.lock = threading.Lock()
        self.clock = clock

    def append(self, event: str, user_id: str, tool: str | None = None, action_id: str | None = None,
               detail: dict | None = None) -> dict:
        with self.lock:
            row = self.con.execute("select hash from audit order by seq desc limit 1").fetchone()
            prev = row[0] if row else GENESIS
            ts = self.clock.now().isoformat() if self.clock else ""
            body = {"ts": ts, "user_id": user_id, "event": event, "tool": tool, "action_id": action_id,
                    "detail": _redact(detail or {})}
            h = entry_hash(prev, body)
            self.con.execute("insert into audit (ts, user_id, event, tool, action_id, detail, prev, hash) "
                             "values (?, ?, ?, ?, ?, ?, ?, ?)",
                             (ts, user_id, event, tool, action_id, json.dumps(body["detail"], sort_keys=True,
                                                                              ensure_ascii=False), prev, h))
            self.con.commit()
            return {**body, "prev": prev, "hash": h}

    def entries(self, user_id: str | None = None) -> list[dict]:
        with self.lock:
            sql = "select seq, ts, user_id, event, tool, action_id, detail, prev, hash from audit"
            rows = self.con.execute(sql + (" where user_id = ?" if user_id else "") + " order by seq",
                                    (user_id,) if user_id else ()).fetchall()
        return [{"seq": r[0], "ts": r[1], "user_id": r[2], "event": r[3], "tool": r[4], "action_id": r[5],
                 "detail": json.loads(r[6]), "prev": r[7], "hash": r[8]} for r in rows]

    def verify(self) -> int | None:
        """Sequence number of the first entry that breaks the chain, or None if the log is intact."""
        prev = GENESIS
        for e in self.entries():
            body = {k: e[k] for k in ("ts", "user_id", "event", "tool", "action_id", "detail")}
            if e["prev"] != prev or entry_hash(prev, body) != e["hash"]:
                return e["seq"]
            prev = e["hash"]
        return None
