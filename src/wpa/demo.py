"""SYNTHETIC demo corpus (data/demo/threads.json): runs the whole pipeline offline, in tests and in Docker."""
from __future__ import annotations

import json
from email.utils import parseaddr
from pathlib import Path

from . import config
from .corpus import Message, build_threads, clean_body, pseudonymise_messages, uid_for


def load_demo(path: Path | None = None) -> list[Message]:
    rows = json.loads((path or config.DEMO / "threads.json").read_text(encoding="utf-8"))["messages"]
    out = []
    for r in rows:
        name, addr = parseaddr(r["from"])
        out.append(Message(uid=uid_for(r["message_id"]), message_id=r["message_id"], in_reply_to=r["in_reply_to"],
                           references=[r["in_reply_to"]] if r["in_reply_to"] else [], date=r["date"],
                           sender_addr=addr.lower(), sender_name=name, subject=r["subject"],
                           body=clean_body(r["body"])))
    out.sort(key=lambda m: (m.date, m.message_id))
    build_threads(out)
    pseudonymise_messages(out)
    return out
