"""Tool schemas, argument coercion and the rules of the mock services (SYNTHETIC workspace, fixed clock)."""
import pytest

from wpa.tools import ToolError, ToolRegistry


@pytest.fixture
def reg(workspace):
    return ToolRegistry(workspace)


def test_schema_errors_are_specific(reg):
    assert reg.schema_errors("calendar.list_events", {}) == ["(arguments): 'date' is a required property"]
    assert reg.schema_errors("calendar.list_events", {"date": "3 Dec"}) == [
        "date: '3 Dec' does not match '^\\\\d{4}-\\\\d{2}-\\\\d{2}$'"]
    assert reg.schema_errors("tasks.update_task", {"task_id": "TSK-1", "status": "closed"}) == [
        "status: 'closed' is not one of ['open', 'in_progress', 'done']"]
    errs = reg.schema_errors("docs.get", {"doc_id": "DOC-1", "extra": 1})
    assert len(errs) == 1 and "Additional properties are not allowed" in errs[0]
    assert reg.schema_errors("docs.get", ["DOC-1"]) == ["arguments must be a JSON object"]
    with pytest.raises(ToolError, match="unknown tool"):
        reg.get("calendar.delete_everything")


def test_coercion_repairs_only_two_slips(reg):
    args, changed = reg.coerce("calendar.find_free_slots", {"date": "2026-12-03", "duration_minutes": "30",
                                                            "attendees": '["bob", "chen"]'})
    assert args == {"date": "2026-12-03", "duration_minutes": 30, "attendees": ["bob", "chen"]}
    assert changed == ["duration_minutes", "attendees"]
    assert reg.coerce("calendar.create_event", {"attendees": "['bob']"})[0]["attendees"] == ["bob"]
    assert reg.coerce("calendar.create_event", {"attendees": "bob"})[0]["attendees"] == ["bob"]
    assert reg.coerce("calendar.find_free_slots", {"duration_minutes": "thirty"}) == ({"duration_minutes": "thirty"}, [])
    assert reg.coerce("calendar.create_event", {"attendees": "[1, 2]"})[1] == []        # not a list of names
    assert reg.coerce("calendar.create_event", {"title": "30"})[1] == []                # strings stay strings


def test_calendar_visibility_and_free_slots(reg):
    day = reg.run("alice", "calendar.list_events", {"date": "2026-12-02"})
    assert [e["title"] for e in day["events"]] == ["Security review"]          # Data pipeline sync is not hers
    slots = reg.run("alice", "calendar.find_free_slots", {"date": "2026-12-03", "duration_minutes": 30,
                                                          "attendees": ["bob"]})
    # busy for alice or bob: 11:00-11:30 (go/no-go) and 12:30-13:30 (lunch and learn); first five free half hours
    assert [s["start"][11:16] for s in slots["slots"]] == ["09:00", "09:30", "10:00", "10:30", "11:30"]
    today = reg.run("alice", "calendar.find_free_slots", {"date": "2026-12-01", "duration_minutes": 60})
    # now is 09:00; busy 09:30-09:45 and 14:00-15:30 -> 09:45 is not on the half-hour grid
    assert [s["start"][11:16] for s in today["slots"]] == ["10:00", "10:30", "11:00", "11:30", "12:00"]
    early = reg.run("alice", "calendar.find_free_slots", {"date": "2026-12-01", "duration_minutes": 30,
                                                          "earliest": "07:00"})
    # 07:00-08:30 are free but already past; 09:00-09:30 ends as the standup starts; 09:30 overlaps it
    assert [s["start"][11:16] for s in early["slots"]] == ["09:00", "10:00", "10:30", "11:00", "11:30"]


def test_event_creation_rules(reg):
    ok = reg.check("alice", "calendar.create_event", {"title": "Design review", "start": "2026-12-02T10:30:00+08:00",
                                                      "end": "2026-12-02T11:30:00+08:00", "attendees": ["Eve"]})
    assert ok["attendees"] == ["eve"] and ok["conflicts"] == ["Security review"]
    utc = reg.check("alice", "calendar.create_event", {"title": "x", "start": "2026-12-02T08:00:00Z",
                                                       "end": "2026-12-02T08:30:00Z"})
    assert utc["start"] == "2026-12-02T08:00:00+00:00" and utc["conflicts"] == []
    for args, msg in ((("2026-12-02T11:00:00+08:00", "2026-12-02T10:00:00+08:00"), "end must be after start"),
                      (("2026-11-30T10:00:00+08:00", "2026-11-30T11:00:00+08:00"), "start is in the past"),
                      (("2026-12-02T08:00:00+08:00", "2026-12-02T17:00:00+08:00"), "longer than 8 hours")):
        with pytest.raises(ToolError, match=msg):
            reg.check("alice", "calendar.create_event", {"title": "x", "start": args[0], "end": args[1]})
    with pytest.raises(ToolError, match="unknown user 'zed'"):
        reg.check("alice", "calendar.create_event", {"title": "x", "start": "2026-12-02T10:00:00+08:00",
                                                     "end": "2026-12-02T10:30:00+08:00", "attendees": ["zed"]})


def test_only_the_organiser_cancels(reg):
    with pytest.raises(ToolError, match="only the organiser"):
        reg.check("dana", "calendar.cancel_event", {"event_id": "ev-101"})
    with pytest.raises(ToolError, match="no event 'ev-107'"):
        reg.check("alice", "calendar.cancel_event", {"event_id": "ev-107"})   # not on her calendar at all
    assert reg.check("alice", "calendar.cancel_event", {"event_id": "ev-101"})["title"] == "Platform standup"


def test_document_access(reg):
    assert [r["id"] for r in reg.run("bob", "docs.search", {"query": "security incident retro"})["results"]] == []
    assert [r["id"] for r in reg.run("eve", "docs.search", {"query": "security incident retro"})["results"]] == ["DOC-4"]
    with pytest.raises(ToolError) as private:
        reg.run("bob", "docs.get", {"doc_id": "DOC-4"})
    with pytest.raises(ToolError) as missing:
        reg.run("bob", "docs.get", {"doc_id": "DOC-99"})
    assert str(private.value).replace("DOC-4", "X") == str(missing.value).replace("DOC-99", "X")
    with pytest.raises(ToolError, match="only the owner"):
        reg.check("bob", "docs.share", {"doc_id": "DOC-3", "with_user": "chen"})


def test_tasks(reg):
    mine = reg.run("alice", "tasks.list_tasks", {"assignee": "me", "status": "open"})
    assert [t["id"] for t in mine["tasks"]] == ["TSK-3", "TSK-4"]                 # sorted by due date
    assert reg.check("alice", "tasks.create_task", {"title": "Fix it", "assignee": "Bob Lim"})["assignee"] == "bob"
    with pytest.raises(ToolError, match="due_date is in the past"):
        reg.check("alice", "tasks.create_task", {"title": "Fix it", "assignee": "bob", "due_date": "2026-11-30"})
    with pytest.raises(ToolError, match="no task 'TSK-2'"):
        reg.check("alice", "tasks.update_task", {"task_id": "TSK-2", "status": "done"})   # eve's own task
    with pytest.raises(ToolError, match="is a read tool"):
        reg.check("alice", "tasks.list_tasks", {})
