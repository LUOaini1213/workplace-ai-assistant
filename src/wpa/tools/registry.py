"""Tool specifications: JSON Schemas, read/write flags, validation and execution against the workspace."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Callable

import jsonschema

from .services import ToolError, Workspace

DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
DATETIME = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)$"}
HHMM = {"type": "string", "pattern": r"^([01]\d|2[0-3]):[0-5]\d$"}
USERS = {"type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": 20}


def obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _parse_list(text: str) -> list | None:
    """'["a", "b"]' or "['a', 'b']" -> list of strings; a bare name 'a' -> ['a']; anything else -> None."""
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                value = loader(s)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(value, list) and all(isinstance(v, str) for v in value):
                return value
        return None
    if s and re.fullmatch(r"[\w .'-]+", s):
        return [s]
    return None


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict
    write: bool
    run: Callable[[Workspace, str, dict], dict]
    check: Callable[[Workspace, str, dict], dict] | None = None   # write tools: validate, no side effects

    def prompt_line(self) -> str:
        tag = " [write]" if self.write else ""
        return f"- {self.name}{tag}: {self.description} Arguments: {json.dumps(self.schema, separators=(',', ':'))}"


TOOLS = [
    ToolSpec("calendar.list_events", "List the user's events on one day.",
             obj({"date": DATE}, ["date"]), False,
             lambda ws, u, a: ws.calendar.list_events(u, **a)),
    ToolSpec("calendar.find_free_slots", "Find free slots for the user and optional attendees on one day "
             "(working hours 09:00-18:00 unless given).",
             obj({"date": DATE, "duration_minutes": {"type": "integer", "minimum": 1, "maximum": 480},
                  "attendees": USERS, "earliest": HHMM, "latest": HHMM}, ["date", "duration_minutes"]), False,
             lambda ws, u, a: ws.calendar.find_free_slots(u, **a)),
    ToolSpec("calendar.create_event", "Create an event with the user as organiser.",
             obj({"title": {"type": "string", "minLength": 1, "maxLength": 120}, "start": DATETIME, "end": DATETIME,
                  "attendees": USERS, "location": {"type": "string", "maxLength": 120}}, ["title", "start", "end"]),
             True, lambda ws, u, a: ws.calendar.create_event(u, **a),
             lambda ws, u, a: ws.calendar.check_create(u, **a)),
    ToolSpec("calendar.cancel_event", "Cancel an event the user organises (event ids come from calendar.list_events).",
             obj({"event_id": {"type": "string", "pattern": r"^ev-\d+$"}}, ["event_id"]), True,
             lambda ws, u, a: ws.calendar.cancel_event(u, **a), lambda ws, u, a: ws.calendar.check_cancel(u, **a)),
    ToolSpec("tasks.list_tasks", "List tasks assigned to a user ('me' for the user), optionally by status.",
             obj({"assignee": {"type": "string", "minLength": 1},
                  "status": {"type": "string", "enum": ["open", "in_progress", "done"]}}, []), False,
             lambda ws, u, a: ws.tasks.list_tasks(u, **a)),
    ToolSpec("tasks.create_task", "Create a task in the tracker.",
             obj({"title": {"type": "string", "minLength": 1, "maxLength": 160}, "assignee": {"type": "string"},
                  "due_date": DATE, "priority": {"type": "string", "enum": ["low", "normal", "high"]}},
                 ["title", "assignee"]), True,
             lambda ws, u, a: ws.tasks.create_task(u, **a), lambda ws, u, a: ws.tasks.check_create(u, **a)),
    ToolSpec("tasks.update_task", "Change a task's status.",
             obj({"task_id": {"type": "string", "pattern": r"^TSK-\d+$"},
                  "status": {"type": "string", "enum": ["open", "in_progress", "done"]}}, ["task_id", "status"]),
             True, lambda ws, u, a: ws.tasks.update_task(u, **a), lambda ws, u, a: ws.tasks.check_update(u, **a)),
    ToolSpec("docs.search", "Search documents the user can read.",
             obj({"query": {"type": "string", "minLength": 1, "maxLength": 200}}, ["query"]), False,
             lambda ws, u, a: ws.docs.search(u, **a)),
    ToolSpec("docs.get", "Read one document by id.",
             obj({"doc_id": {"type": "string", "pattern": r"^DOC-\d+$"}}, ["doc_id"]), False,
             lambda ws, u, a: ws.docs.get(u, **a)),
    ToolSpec("docs.create", "Create a document owned by the user.",
             obj({"title": {"type": "string", "minLength": 1, "maxLength": 120},
                  "content": {"type": "string", "maxLength": 5000}, "folder": {"type": "string", "maxLength": 60}},
                 ["title", "content"]), True,
             lambda ws, u, a: ws.docs.create(u, **a), lambda ws, u, a: ws.docs.check_create(u, **a)),
    ToolSpec("docs.share", "Share a document the user owns with another user.",
             obj({"doc_id": {"type": "string", "pattern": r"^DOC-\d+$"}, "with_user": {"type": "string"}},
                 ["doc_id", "with_user"]), True,
             lambda ws, u, a: ws.docs.share(u, **a), lambda ws, u, a: ws.docs.check_share(u, **a)),
]


class ToolRegistry:
    def __init__(self, workspace: Workspace, tools: list[ToolSpec] | None = None):
        self.workspace = workspace
        self.tools = {t.name: t for t in (tools or TOOLS)}

    def get(self, name: str) -> ToolSpec:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}; available: {', '.join(sorted(self.tools))}")
        return self.tools[name]

    def coerce(self, name: str, args) -> tuple[dict, list[str]]:
        """Schema-guided repair of two common small-model slips, applied before validation:
        a JSON-encoded list sent as a string ('["bob"]', or a single "bob") where an array is declared, and a
        digit string where an integer is declared. Returns the new arguments and the fields changed."""
        spec = self.get(name)
        if not isinstance(args, dict):
            return args, []
        out, changed = dict(args), []
        for key, rule in spec.schema.get("properties", {}).items():
            if key not in out:
                continue
            value = out[key]
            if rule.get("type") == "array" and isinstance(value, str):
                parsed = _parse_list(value)
                if parsed is not None:
                    out[key], changed = parsed, changed + [key]
            elif rule.get("type") == "integer" and isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
                out[key], changed = int(value), changed + [key]
        return out, changed

    def schema_errors(self, name: str, args) -> list[str]:
        spec = self.get(name)
        if not isinstance(args, dict):
            return ["arguments must be a JSON object"]
        v = jsonschema.Draft202012Validator(spec.schema)
        return sorted(f"{'/'.join(map(str, e.path)) or '(arguments)'}: {e.message}" for e in v.iter_errors(args))

    def validate(self, name: str, args) -> None:
        errors = self.schema_errors(name, args)
        if errors:
            raise ToolError("invalid arguments: " + "; ".join(errors))

    def check(self, user: str, name: str, args: dict) -> dict:
        """Schema and service validation for a write, without side effects; returns the normalised preview."""
        self.validate(name, args)
        spec = self.get(name)
        if not spec.write:
            raise ToolError(f"{name} is a read tool")
        return spec.check(self.workspace, user, args)

    def run(self, user: str, name: str, args: dict) -> dict:
        self.validate(name, args)
        return self.get(name).run(self.workspace, user, args)

    def prompt(self) -> str:
        return "\n".join(t.prompt_line() for t in self.tools.values())
