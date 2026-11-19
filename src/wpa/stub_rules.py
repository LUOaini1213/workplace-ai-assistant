"""Rules behind ``StubLLM``. They read the same prompts as a model and answer by word overlap and regexes.

This is a deterministic baseline for offline runs. It was written alongside the evaluation tasks, so its
scores are optimistic for a rule system.
"""
from __future__ import annotations

import json
import re

from .text import sentences, tokenize, truncate_words

SOURCE = re.compile(r"^\[S(\d+)\] ([^\n]*)\n(.*?)(?=\n\n\[S\d+\] |\n\nQUESTION:)", re.S | re.M)
MESSAGE = re.compile(r"^\[M(\d+)\] [^|\n]*\| (P-[0-9a-f]{6}|P-unknown) \|[^\n]*\n(.*?)(?=\n\n\[M\d+\] |\Z)", re.S | re.M)
DECISION = re.compile(r"\b(vote passes|vote passed|has passed|we agreed|agreed to|decided|is approved|was approved)\b", re.I)
SELF_ACTION = re.compile(r"\b(I will|I'll|I am going to)\b", re.I)
ASK_ACTION = re.compile(r"\b(can you|could you|please)\b", re.I)


def respond(system: str, messages: list[dict]) -> str:
    if system.startswith("TASK: cited_qa"):
        return qa(messages[-1]["content"])
    if system.startswith("TASK: thread_digest"):
        return digest(messages[-1]["content"])
    if system.startswith("TASK: agent_step"):
        return agent(system, messages)
    return ""


def qa(user: str) -> str:
    q = user.split("QUESTION:", 1)[-1]
    qt = set(tokenize(q))
    best, best_n, best_text = 0, 0, ""
    for m in SOURCE.finditer(user):
        n = len(qt & set(tokenize(m.group(2) + " " + m.group(3))))
        if n > best_n:
            best, best_n, best_text = int(m.group(1)), n, m.group(3)
    if best_n < 2 or not best_text.strip():
        return "NOT_FOUND"
    first = (sentences(best_text) or [best_text])[0]
    return f"{truncate_words(first, 40)} [S{best}]"


def digest(user: str) -> str:
    blocks = [(int(m.group(1)), m.group(2), m.group(3)) for m in MESSAGE.finditer(user)]
    out = {"summary": "", "decisions": [], "action_items": []}
    if blocks:
        out["summary"] = truncate_words((sentences(blocks[0][2]) or [""])[0], 60)
    for label, sender, text in blocks:
        for s in sentences(text):
            if DECISION.search(s):
                out["decisions"].append({"text": truncate_words(s, 40), "evidence": [f"M{label}"]})
            if SELF_ACTION.search(s):
                out["action_items"].append({"task": truncate_words(s, 30), "owner": sender, "evidence": [f"M{label}"]})
            elif ASK_ACTION.search(s):
                out["action_items"].append({"task": truncate_words(s, 30), "owner": "unassigned",
                                            "evidence": [f"M{label}"]})
    return json.dumps(out)


# ----------------------------------------------------------------------------------------------- agent
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                      "nov", "dec"], 1)}
ISO_DATE = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
DAY_MONTH = re.compile(r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:\s+(20\d\d))?\b", re.I)
TIME_12 = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*(am|pm)\b", re.I)
TIME_24 = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
DURATION = re.compile(r"\b(\d{1,3})[- ]?(?:minute|min)s?\b", re.I)


def _date(text: str, default_year: int = 2026) -> str | None:
    m = ISO_DATE.search(text)
    if m:
        return m.group(0)
    m = DAY_MONTH.search(text)
    if m:
        year = int(m.group(3) or default_year)
        return f"{year:04d}-{MONTHS[m.group(2).lower()[:3]]:02d}-{int(m.group(1)):02d}"
    return None


def _time(text: str) -> str | None:
    m = TIME_12.search(text)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return f"{h:02d}:{int(m.group(2) or 0):02d}"
    m = TIME_24.search(text)
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


def _add_minutes(hhmm: str, minutes: int) -> str:
    total = int(hhmm[:2]) * 60 + int(hhmm[3:]) + minutes
    return f"{total // 60 % 24:02d}:{total % 60:02d}"


def _call(tool: str, args: dict) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": args})


def _final(text: str) -> str:
    return json.dumps({"action": "final_answer", "answer": text})


def agent(system: str, messages: list[dict]) -> str:
    last = messages[-1]["content"] if messages else ""
    if last.startswith("TOOL_RESULT"):
        return _final("Here is what I found: " + truncate_words(last[len("TOOL_RESULT"):].strip(), 60))
    if last.startswith("TOOL_ERROR"):
        return _final("I could not do that: " + truncate_words(last[len("TOOL_ERROR"):].strip(), 40))
    text = last
    low = text.lower()
    memory = system.split("Memory notes about this user:", 1)[-1].split("Tools:", 1)[0]
    date = _date(text)
    when = _time(text)
    if when is None and "preferred time" in low:
        when = _time(memory)
    mins = int(DURATION.search(text).group(1)) if DURATION.search(text) else 30
    people = re.findall(r"\bwith ([a-z]+(?:(?:,\s*|\s+and\s+)[a-z]+)*)", low)
    attendees = re.split(r",\s*|\s+and\s+", people[0]) if people else []
    title_m = re.search(r"\b(?:about|titled|called)\s+[\"']?([^\"'.,?]+)", text, re.I)
    title = title_m.group(1).strip() if title_m else "Meeting"
    if re.search(r"\b(schedule|book|set up|arrange)\b", low) and date and when:
        return _call("calendar.create_event", {"title": title, "start": f"{date}T{when}:00+08:00",
                                               "end": f"{date}T{_add_minutes(when, mins)}:00+08:00",
                                               "attendees": attendees})
    if re.search(r"\b(free|available|slot)\b", low) and date:
        return _call("calendar.find_free_slots", {"date": date, "duration_minutes": mins})
    if re.search(r"\b(calendar|meetings|events)\b", low) and date:
        return _call("calendar.list_events", {"date": date})
    if re.search(r"\b(create|add|open)\b.*\btask\b", low):
        who = re.search(r"\b(?:for|assign(?:ed)? to)\s+([a-z]+)\b", low)
        args = {"title": title if title_m else truncate_words(text, 8), "assignee": who.group(1) if who else "me"}
        if date:
            args["due_date"] = date
        return _call("tasks.create_task", args)
    if re.search(r"\btasks?\b", low):
        return _call("tasks.list_tasks", {"assignee": "me"})
    if re.search(r"\b(doc|docs|document|documents|runbook|notes)\b", low):
        q = re.sub(r"\b(find|search|for|the|a|doc|docs|document|documents|please|me)\b", " ", low)
        return _call("docs.search", {"query": " ".join(q.split())[:80] or text[:80]})
    if "what" in low and "prefer" in low and memory.strip() and memory.strip() != "(none)":
        return _final("From your notes: " + truncate_words(memory.strip().lstrip("- "), 30))
    return _final("I can help with your calendar, tasks and documents. What would you like to do?")
