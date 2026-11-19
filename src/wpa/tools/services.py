"""Mock enterprise services: a directory, a calendar, a task tracker and a document store.

They hold SYNTHETIC data (data/demo/workspace.json) in memory and enforce the rules a real service would:
visibility per user, organiser-only cancellation, owner-only sharing, valid times and known users.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .. import config
from ..index import BM25
from ..text import tokenize


class ToolError(Exception):
    """A request the service refuses; the message is shown to the model and the user."""


@dataclass
class FixedClock:
    iso: str = config.NOW

    def now(self) -> datetime:
        return datetime.fromisoformat(self.iso)


def parse_dt(value: str, field: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        raise ToolError(f"{field} must be an ISO 8601 date-time such as 2026-12-03T14:00:00+08:00") from None
    if dt.tzinfo is None:
        raise ToolError(f"{field} needs a UTC offset, for example +08:00")
    return dt


def parse_date(value: str, field: str = "date") -> datetime:
    try:
        return datetime.fromisoformat(f"{value}T00:00:00{config.TIMEZONE}")
    except (TypeError, ValueError):
        raise ToolError(f"{field} must be a date such as 2026-12-03") from None


class Directory:
    def __init__(self, users: list[dict]):
        self.users = {u["id"]: u for u in users}

    def resolve(self, ref: str, me: str) -> str:
        """User id from an id, a first name, a full name or 'me' (case-insensitive)."""
        key = str(ref).strip().lower()
        if key in ("me", "myself", "i"):
            return me
        for uid, u in self.users.items():
            if key in (uid, u["name"].lower(), u["name"].split()[0].lower()):
                return uid
        raise ToolError(f"unknown user {ref!r}; known users: {', '.join(sorted(self.users))}")


class Calendar:
    def __init__(self, events: list[dict], directory: Directory, clock: FixedClock):
        self.events = {e["id"]: e for e in events}
        self.directory, self.clock = directory, clock
        self.next_id = 1000

    def _visible(self, user: str) -> list[dict]:
        return [e for e in self.events.values() if user == e["organizer"] or user in e["attendees"]]

    def list_events(self, user: str, date: str) -> dict:
        day = parse_date(date)
        rows = [e for e in self._visible(user)
                if day <= parse_dt(e["start"], "start") < day + timedelta(days=1)]
        rows.sort(key=lambda e: e["start"])
        return {"date": date, "events": [{k: e[k] for k in ("id", "title", "start", "end", "attendees")} for e in rows]}

    def busy(self, users: list[str], start: datetime, end: datetime) -> list[dict]:
        return [e for e in self.events.values()
                if (e["organizer"] in users or set(users) & set(e["attendees"]))
                and parse_dt(e["start"], "start") < end and start < parse_dt(e["end"], "end")]

    def find_free_slots(self, user: str, date: str, duration_minutes: int, attendees: list[str] | None = None,
                        earliest: str = "09:00", latest: str = "18:00") -> dict:
        people = [user] + [self.directory.resolve(a, user) for a in attendees or []]
        day = parse_date(date)
        try:
            lo = day + timedelta(hours=int(earliest[:2]), minutes=int(earliest[3:5]))
            hi = day + timedelta(hours=int(latest[:2]), minutes=int(latest[3:5]))
        except (TypeError, ValueError, IndexError):
            raise ToolError("earliest and latest must be HH:MM") from None
        if not 0 < duration_minutes <= 480:
            raise ToolError("duration_minutes must be between 1 and 480")
        slots, t, step = [], lo, timedelta(minutes=30)
        while t + timedelta(minutes=duration_minutes) <= hi and len(slots) < 5:
            end = t + timedelta(minutes=duration_minutes)
            if t >= self.clock.now() and not self.busy(people, t, end):
                slots.append({"start": t.isoformat(), "end": end.isoformat()})
            t += step
        return {"date": date, "attendees": people, "duration_minutes": duration_minutes, "slots": slots}

    def check_create(self, user: str, title: str, start: str, end: str, attendees: list[str] | None = None,
                     location: str | None = None) -> dict:
        s, e = parse_dt(start, "start"), parse_dt(end, "end")
        if e <= s:
            raise ToolError("end must be after start")
        if e - s > timedelta(hours=8):
            raise ToolError("events longer than 8 hours are not supported")
        if s < self.clock.now():
            raise ToolError("start is in the past")
        people = list(dict.fromkeys([self.directory.resolve(a, user) for a in attendees or []]))
        conflicts = [c["title"] for c in self.busy([user] + people, s, e)]
        return {"title": title.strip(), "start": s.isoformat(), "end": e.isoformat(), "attendees": people,
                "location": location, "conflicts": conflicts}

    def create_event(self, user: str, **kw) -> dict:
        ev = self.check_create(user, **kw)
        self.next_id += 1
        event = {"id": f"ev-{self.next_id}", "organizer": user, **{k: ev[k] for k in ("title", "start", "end")},
                 "attendees": list(dict.fromkeys([user] + ev["attendees"]))}
        if ev["location"]:
            event["location"] = ev["location"]
        self.events[event["id"]] = event
        return {"created": event, "conflicts": ev["conflicts"]}

    def check_cancel(self, user: str, event_id: str) -> dict:
        e = self.events.get(event_id)
        if e is None or (user != e["organizer"] and user not in e["attendees"]):
            raise ToolError(f"no event {event_id!r} on your calendar; event ids come from calendar.list_events")
        if e["organizer"] != user:
            raise ToolError("only the organiser can cancel this event")
        return {"event_id": event_id, "title": e["title"], "start": e["start"]}

    def cancel_event(self, user: str, event_id: str) -> dict:
        info = self.check_cancel(user, event_id)
        del self.events[event_id]
        return {"cancelled": info}


class TaskTracker:
    STATUSES = ("open", "in_progress", "done")

    def __init__(self, tasks: list[dict], directory: Directory, clock: FixedClock):
        self.tasks = {t["id"]: t for t in tasks}
        self.directory, self.clock = directory, clock
        self.next_id = max([int(t["id"].split("-")[1]) for t in tasks] or [0])

    def list_tasks(self, user: str, assignee: str = "me", status: str | None = None) -> dict:
        who = self.directory.resolve(assignee, user)
        rows = [t for t in self.tasks.values() if t["assignee"] == who and (status is None or t["status"] == status)]
        rows.sort(key=lambda t: (t["due_date"] or "9999", t["id"]))
        return {"assignee": who, "tasks": rows}

    def check_create(self, user: str, title: str, assignee: str = "me", due_date: str | None = None,
                     priority: str = "normal") -> dict:
        if not title.strip():
            raise ToolError("title is empty")
        who = self.directory.resolve(assignee, user)
        if due_date is not None and parse_date(due_date, "due_date") < parse_date(self.clock.now().date().isoformat()):
            raise ToolError("due_date is in the past")
        return {"title": title.strip(), "assignee": who, "due_date": due_date, "priority": priority}

    def create_task(self, user: str, **kw) -> dict:
        t = self.check_create(user, **kw)
        self.next_id += 1
        task = {"id": f"TSK-{self.next_id}", "creator": user, "status": "open", **t}
        self.tasks[task["id"]] = task
        return {"created": task}

    def check_update(self, user: str, task_id: str, status: str) -> dict:
        t = self.tasks.get(task_id)
        if t is None or user not in (t["assignee"], t["creator"]):
            raise ToolError(f"no task {task_id!r} assigned to or created by you")
        if status not in self.STATUSES:
            raise ToolError(f"status must be one of {', '.join(self.STATUSES)}")
        return {"task_id": task_id, "title": t["title"], "from": t["status"], "to": status}

    def update_task(self, user: str, task_id: str, status: str) -> dict:
        info = self.check_update(user, task_id, status)
        self.tasks[task_id]["status"] = status
        return {"updated": info}


class DocumentStore:
    def __init__(self, documents: list[dict], directory: Directory):
        self.docs = {d["id"]: d for d in documents}
        self.directory = directory
        self.next_id = max([int(d["id"].split("-")[1]) for d in documents] or [0])

    def visible(self, user: str, doc: dict) -> bool:
        return user == doc["owner"] or "everyone" in doc["shared_with"] or user in doc["shared_with"]

    def search(self, user: str, query: str, limit: int = 3) -> dict:
        docs = [d for d in self.docs.values() if self.visible(user, d)]
        bm = BM25([tokenize(d["title"] + " " + d["content"]) for d in docs])
        scores = bm.scores(query)
        order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]["id"]))
        hits = [{"id": docs[i]["id"], "title": docs[i]["title"], "folder": docs[i]["folder"],
                 "snippet": docs[i]["content"][:160]} for i in order if scores[i] > 0][:limit]
        return {"query": query, "results": hits}

    def get(self, user: str, doc_id: str) -> dict:
        d = self.docs.get(doc_id)
        if d is None or not self.visible(user, d):
            raise ToolError(f"no document {doc_id!r} that you can read")   # same message: no existence leak
        return {k: d[k] for k in ("id", "title", "folder", "owner", "content")}

    def check_create(self, user: str, title: str, content: str, folder: str = "notes") -> dict:
        if not title.strip():
            raise ToolError("title is empty")
        return {"title": title.strip(), "content": content, "folder": folder}

    def create(self, user: str, **kw) -> dict:
        d = self.check_create(user, **kw)
        self.next_id += 1
        doc = {"id": f"DOC-{self.next_id}", "owner": user, "shared_with": [], **d}
        self.docs[doc["id"]] = doc
        return {"created": {k: doc[k] for k in ("id", "title", "folder")}}

    def check_share(self, user: str, doc_id: str, with_user: str) -> dict:
        d = self.docs.get(doc_id)
        if d is None or not self.visible(user, d):
            raise ToolError(f"no document {doc_id!r} that you can read")
        if d["owner"] != user:
            raise ToolError("only the owner can share this document")
        return {"doc_id": doc_id, "title": d["title"], "with_user": self.directory.resolve(with_user, user)}

    def share(self, user: str, doc_id: str, with_user: str) -> dict:
        info = self.check_share(user, doc_id, with_user)
        if info["with_user"] not in self.docs[doc_id]["shared_with"]:
            self.docs[doc_id]["shared_with"].append(info["with_user"])
        return {"shared": info}


class Workspace:
    def __init__(self, seed: dict, clock: FixedClock | None = None):
        seed = copy.deepcopy(seed)
        self.clock = clock or FixedClock()
        self.directory = Directory(seed["users"])
        self.calendar = Calendar(seed["events"], self.directory, self.clock)
        self.tasks = TaskTracker(seed["tasks"], self.directory, self.clock)
        self.docs = DocumentStore(seed["documents"], self.directory)

    @classmethod
    def demo(cls, clock: FixedClock | None = None, path: Path | None = None) -> "Workspace":
        return cls(json.loads((path or config.DEMO / "workspace.json").read_text(encoding="utf-8")), clock)
