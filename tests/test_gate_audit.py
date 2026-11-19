"""Human confirmation for writes and the hash-chained audit log."""
import json
from datetime import datetime, timedelta

import pytest

from wpa.tools import ActionGate, AuditLog, ToolError, ToolRegistry

EVENT = {"title": "Release sync", "start": "2026-12-03T15:00:00+08:00", "end": "2026-12-03T15:30:00+08:00",
         "attendees": ["bob"]}


@pytest.fixture
def setup(workspace, clock):
    audit = AuditLog(clock=clock)
    return ActionGate(ToolRegistry(workspace), audit), audit, workspace


def test_a_write_waits_for_confirmation_and_runs_once(setup):
    gate, audit, ws = setup
    before = len(ws.calendar.events)
    action = gate.propose("alice", "calendar.create_event", EVENT, session_id="s1")
    assert action.status == "pending" and len(ws.calendar.events) == before
    assert action.summary == ("Create event 'Release sync' from 2026-12-03T15:00:00+08:00 to "
                              "2026-12-03T15:30:00+08:00 with bob")
    assert gate.pending("alice") == [action] and gate.pending("bob") == []
    done = gate.confirm("alice", action.id)
    again = gate.confirm("alice", action.id)
    assert done.status == again.status == "executed" and done.executions == 1
    assert len(ws.calendar.events) == before + 1
    assert [e["event"] for e in audit.entries()] == ["proposed", "confirmed", "executed"]


def test_only_the_requesting_user_can_decide(setup):
    gate, audit, ws = setup
    action = gate.propose("alice", "calendar.create_event", EVENT)
    with pytest.raises(PermissionError):
        gate.confirm("bob", action.id)
    with pytest.raises(PermissionError):
        gate.reject("bob", action.id)
    assert action.status == "pending"
    assert [e["event"] for e in audit.entries("bob")] == ["denied", "denied"]


def test_expired_and_rejected_actions_never_run(setup, clock):
    gate, audit, ws = setup
    before = len(ws.calendar.events)
    late = gate.propose("alice", "calendar.create_event", EVENT)
    clock.iso = (datetime.fromisoformat(clock.iso) + timedelta(minutes=16)).isoformat()
    assert gate.confirm("alice", late.id).status == "expired"
    no = gate.propose("alice", "calendar.create_event", EVENT)
    assert gate.reject("alice", no.id).status == "rejected"
    assert gate.confirm("alice", no.id).status == "rejected"
    assert len(ws.calendar.events) == before


def test_invalid_writes_are_refused_at_proposal(setup):
    gate, audit, _ = setup
    with pytest.raises(ToolError, match="end must be after start"):
        gate.propose("alice", "calendar.create_event", {**EVENT, "end": "2026-12-03T14:00:00+08:00"})
    with pytest.raises(ToolError, match="changes data"):
        gate.read("alice", "calendar.create_event", EVENT)
    assert audit.entries()[0]["event"] == "rejected_by_validation"


def test_failed_execution_is_recorded(setup):
    gate, audit, ws = setup
    action = gate.propose("alice", "calendar.cancel_event", {"event_id": "ev-104"})
    del ws.calendar.events["ev-104"]                       # gone between proposal and confirmation
    assert gate.confirm("alice", action.id).status == "failed"
    assert audit.entries()[-1]["event"] == "failed"


def test_reads_are_audited(setup):
    gate, audit, _ = setup
    gate.read("alice", "calendar.list_events", {"date": "2026-12-03"})
    with pytest.raises(ToolError):
        gate.read("alice", "calendar.list_events", {"date": "tomorrow"})
    assert [e["event"] for e in audit.entries()] == ["read", "read_failed"]


def test_audit_chain_detects_edits_and_redacts_pii(clock):
    audit = AuditLog(clock=clock)
    audit.append("note", "alice", detail={"text": "call +65 9123 4567 or mail a@b.org"})
    audit.append("note", "alice", detail={"n": 1})
    audit.append("note", "bob", detail={"n": 2})
    assert audit.verify() is None
    assert audit.entries()[0]["detail"]["text"] == "call [PHONE] or mail [EMAIL]"
    assert audit.entries()[1]["prev"] == audit.entries()[0]["hash"]
    audit.con.execute("update audit set detail = ? where seq = 2", (json.dumps({"n": 99}),))
    assert audit.verify() == 2
    audit.con.execute("update audit set detail = ? where seq = 2", (json.dumps({"n": 1}),))
    audit.con.execute("delete from audit where seq = 2")
    assert audit.verify() == 3


def test_each_audit_hash_covers_the_previous_hash():
    # added in review 2026-11-19: the chain must bind every entry to its predecessor, not only to its own body
    from wpa.tools.audit import entry_hash
    body = {"ts": "2026-11-19T00:00:00", "user_id": "u1", "event": "read", "tool": "t", "action_id": None,
            "detail": {}}
    assert entry_hash("a" * 64, body) != entry_hash("b" * 64, body)
