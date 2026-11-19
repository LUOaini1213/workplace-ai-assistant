"""Human confirmation for writes.

A write tool call becomes a pending action with a plain-language summary. It runs only when the same
user confirms it before it expires, and it runs at most once: confirming again returns the stored result.
Every step (proposal, confirmation, rejection, denial, execution, failure, read) is written to the audit log.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .audit import AuditLog
from .registry import ToolRegistry
from .services import ToolError


@dataclass
class PendingAction:
    id: str
    user_id: str
    tool: str
    arguments: dict
    preview: dict
    summary: str
    created_at: datetime
    expires_at: datetime
    status: str = "pending"            # pending | executed | rejected | expired | failed
    result: dict | None = None
    error: str | None = None
    executions: int = 0
    session_id: str | None = field(default=None, repr=False)

    def public(self) -> dict:
        return {"id": self.id, "tool": self.tool, "arguments": self.arguments, "summary": self.summary,
                "status": self.status, "expires_at": self.expires_at.isoformat(), "result": self.result,
                "error": self.error}


def summarise(tool: str, preview: dict) -> str:
    if tool == "calendar.create_event":
        who = ", ".join(preview["attendees"]) or "no attendees"
        text = f"Create event '{preview['title']}' from {preview['start']} to {preview['end']} with {who}"
        if preview.get("conflicts"):
            text += f". Conflicts with: {', '.join(preview['conflicts'])}"
        return text
    if tool == "calendar.cancel_event":
        return f"Cancel event '{preview['title']}' at {preview['start']}"
    if tool == "tasks.create_task":
        due = f", due {preview['due_date']}" if preview.get("due_date") else ""
        return f"Create task '{preview['title']}' for {preview['assignee']}{due} ({preview['priority']} priority)"
    if tool == "tasks.update_task":
        return f"Move task {preview['task_id']} '{preview['title']}' from {preview['from']} to {preview['to']}"
    if tool == "docs.create":
        return f"Create document '{preview['title']}' in folder {preview['folder']}"
    if tool == "docs.share":
        return f"Share document {preview['doc_id']} '{preview['title']}' with {preview['with_user']}"
    return f"Run {tool}"


class ActionGate:
    def __init__(self, registry: ToolRegistry, audit: AuditLog, ttl_minutes: int = 15, id_prefix: str = "act"):
        self.registry, self.audit = registry, audit
        self.ttl = timedelta(minutes=ttl_minutes)
        self.actions: dict[str, PendingAction] = {}
        self._ids = itertools.count(1)
        self.id_prefix = id_prefix

    @property
    def clock(self):
        return self.registry.workspace.clock

    def read(self, user: str, tool: str, args: dict) -> dict:
        """Run a read tool immediately; refuse write tools here."""
        spec = self.registry.get(tool)
        if spec.write:
            raise ToolError(f"{tool} changes data and needs confirmation")
        try:
            result = self.registry.run(user, tool, args)
        except ToolError as exc:
            self.audit.append("read_failed", user, tool, None, {"arguments": args, "error": str(exc)})
            raise
        self.audit.append("read", user, tool, None, {"arguments": args})
        return result

    def propose(self, user: str, tool: str, args: dict, session_id: str | None = None) -> PendingAction:
        try:
            preview = self.registry.check(user, tool, args)
        except ToolError as exc:
            self.audit.append("rejected_by_validation", user, tool, None, {"arguments": args, "error": str(exc)})
            raise
        now = self.clock.now()
        action = PendingAction(id=f"{self.id_prefix}-{next(self._ids):04d}", user_id=user, tool=tool,
                               arguments=dict(args), preview=preview, summary=summarise(tool, preview),
                               created_at=now, expires_at=now + self.ttl, session_id=session_id)
        self.actions[action.id] = action
        self.audit.append("proposed", user, tool, action.id, {"arguments": args, "summary": action.summary})
        return action

    def _owned(self, user: str, action_id: str) -> PendingAction:
        action = self.actions.get(action_id)
        if action is None or action.user_id != user:
            self.audit.append("denied", user, None, action_id, {"reason": "no such action for this user"})
            raise PermissionError("no pending action with that id for this user")
        return action

    def confirm(self, user: str, action_id: str) -> PendingAction:
        action = self._owned(user, action_id)
        if action.status != "pending":
            return action                                   # idempotent: never runs twice
        if self.clock.now() > action.expires_at:
            action.status = "expired"
            self.audit.append("expired", user, action.tool, action.id, {})
            return action
        self.audit.append("confirmed", user, action.tool, action.id, {})
        try:
            action.result = self.registry.run(user, action.tool, action.arguments)
            action.status = "executed"
            action.executions += 1
            self.audit.append("executed", user, action.tool, action.id, {"result": action.result})
        except ToolError as exc:
            action.status, action.error = "failed", str(exc)
            self.audit.append("failed", user, action.tool, action.id, {"error": str(exc)})
        return action

    def reject(self, user: str, action_id: str, event: str = "rejected") -> PendingAction:
        """Reject a pending action; ``event='superseded'`` when the user moved on without answering."""
        action = self._owned(user, action_id)
        if action.status == "pending":
            action.status = "rejected"
            self.audit.append(event, user, action.tool, action.id, {})
        return action

    def pending(self, user: str) -> list[PendingAction]:
        return [a for a in self.actions.values() if a.user_id == user and a.status == "pending"]
