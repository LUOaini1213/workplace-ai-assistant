"""The LangGraph agent: read and write paths, confirmation, repair, limits, memory and session isolation."""
from datetime import datetime, timedelta

import pytest
from conftest import agent_reply

from wpa.agent import Agent
from wpa.llm import ScriptedLLM
from wpa.memory import LongTermMemory
from wpa.tools import ActionGate, AuditLog, ToolRegistry

EVENT = {"title": "Release sync", "start": "2026-12-03T15:00:00+08:00", "end": "2026-12-03T15:30:00+08:00",
         "attendees": ["bob"]}


@pytest.fixture
def make(workspace, clock):
    def build(replies, **kw):
        llm = ScriptedLLM(replies)
        audit = AuditLog(clock=clock)
        gate = ActionGate(ToolRegistry(workspace), audit)
        agent = Agent(llm, gate, LongTermMemory(clock=clock), **kw)
        return agent, llm, gate, audit
    return build


def test_read_tool_result_goes_back_to_the_model(make):
    agent, llm, _, _ = make([agent_reply("call_tool", tool="calendar.list_events", arguments={"date": "2026-12-03"}),
                             agent_reply("final_answer", answer="Two meetings.")])
    r = agent.chat("alice", "s", "What's on 3 Dec?")
    assert (r.status, r.text, len(r.calls)) == ("answered", "Two meetings.", 2)
    assert r.tool_calls[0]["ok"] and llm.calls[1][-1]["content"].startswith("TOOL_RESULT calendar.list_events\n")
    assert '"ev-104"' in llm.calls[1][-1]["content"]


def test_write_pauses_until_confirmed(make, workspace):
    agent, _, gate, audit = make([agent_reply("call_tool", tool="calendar.create_event", arguments=EVENT)])
    before = len(workspace.calendar.events)
    r = agent.chat("alice", "s", "Book the release sync")
    assert r.status == "needs_confirmation" and r.pending.status == "pending"
    assert len(workspace.calendar.events) == before and agent.waiting_action("alice", "s") == r.pending.id
    done = agent.resume("alice", r.pending.id, approve=True)
    assert done.status == "executed" and len(workspace.calendar.events) == before + 1
    assert agent.waiting_action("alice", "s") is None
    assert [e["event"] for e in audit.entries()] == ["proposed", "confirmed", "executed"]
    assert [h["role"] for h in agent.history("alice", "s")] == ["human", "ai", "ai"]
    assert agent.history("alice", "s")[2]["content"].startswith("Done: Create event 'Release sync'")


def test_rejection_and_other_users(make, workspace):
    agent, _, _, _ = make([agent_reply("call_tool", tool="calendar.create_event", arguments=EVENT)])
    before = len(workspace.calendar.events)
    r = agent.chat("alice", "s", "Book it")
    with pytest.raises(PermissionError):
        agent.resume("bob", r.pending.id, approve=True)
    assert agent.resume("alice", r.pending.id, approve=False).status == "rejected"
    assert len(workspace.calendar.events) == before


def test_a_new_message_supersedes_a_waiting_write(make, workspace):
    agent, _, gate, audit = make([agent_reply("call_tool", tool="calendar.create_event", arguments=EVENT),
                                  agent_reply("final_answer", answer="Ok, something else.")])
    first = agent.chat("alice", "s", "Book it")
    agent.chat("alice", "s", "Actually, never mind")
    assert gate.actions[first.pending.id].status == "rejected"
    assert "superseded" in [e["event"] for e in audit.entries()]
    assert agent.resume("alice", first.pending.id, approve=True).status == "rejected"


def test_resume_after_restart_uses_the_gate(make, workspace, clock):
    agent, llm, gate, _ = make([agent_reply("call_tool", tool="calendar.create_event", arguments=EVENT)])
    r = agent.chat("alice", "s", "Book it")
    fresh = Agent(llm, gate, LongTermMemory(clock=clock))          # new graph, empty checkpointer
    assert fresh.resume("alice", r.pending.id, approve=True).status == "executed"


def test_invalid_output_is_repaired_then_gives_up(make):
    agent, llm, _, _ = make(["not json", agent_reply("final_answer", answer="Hi")])
    r = agent.chat("alice", "s", "hello")
    assert (r.status, r.repairs) == ("answered", 1)
    assert llm.calls[1][-1]["content"].startswith("TOOL_ERROR reply with one JSON object")
    agent, llm, _, _ = make(["x", "y", "z"], max_repairs=2)
    r = agent.chat("alice", "s", "hello")
    assert (r.status, r.text, len(llm.calls)) == ("error", "The model did not return a valid action.", 3)


def test_unknown_tools_and_invalid_writes_get_feedback(make):
    agent, llm, _, _ = make([agent_reply("call_tool", tool="calendar.delete_all", arguments={}),
                             agent_reply("call_tool", tool="calendar.create_event",
                                         arguments={**EVENT, "end": "2026-12-03T14:00:00+08:00"}),
                             agent_reply("final_answer", answer="Sorry.")])
    r = agent.chat("alice", "s", "do things")
    assert r.status == "answered" and r.pending is None
    assert "unknown tool" in r.tool_calls[0]["error"] and "end must be after start" in r.tool_calls[1]["error"]
    assert llm.calls[2][-1]["content"].startswith("TOOL_ERROR calendar.create_event: end must be after start")


def test_step_limit(make):
    read = agent_reply("call_tool", tool="calendar.list_events", arguments={"date": "2026-12-03"})
    agent, llm, _, _ = make([read, read, read, read], max_steps=2, max_repairs=0)
    r = agent.chat("alice", "s", "loop")
    assert (r.status, len(llm.calls)) == ("error", 3) and r.text.startswith("Stopped after the step limit")


def test_coerced_arguments_are_recorded(make):
    agent, _, _, _ = make([agent_reply("call_tool", tool="calendar.find_free_slots",
                                       arguments={"date": "2026-12-03", "duration_minutes": "30",
                                                  "attendees": '["bob"]'}),
                           agent_reply("final_answer", answer="09:00 works.")])
    call = agent.chat("alice", "s", "free slot?").tool_calls[0]
    assert call["ok"] and not call["valid_as_sent"] and call["coerced"] == ["duration_minutes", "attendees"]


def test_memory_commands_skip_the_model_and_notes_stay_with_their_user(make):
    agent, llm, _, _ = make([agent_reply("final_answer", answer="a"), agent_reply("final_answer", answer="b")])
    assert agent.chat("alice", "s", "Remember that I prefer 3 pm").status == "memory" and llm.calls == []
    agent.chat("alice", "s2", "When do I like meetings?")
    agent.chat("bob", "s2", "When do I like meetings?")
    alice_system, bob_system = llm.calls[0][0]["content"], llm.calls[1][0]["content"]
    assert "- I prefer 3 pm" in alice_system and "3 pm" not in bob_system
    assert "Memory notes about this user:\n(none)" in bob_system


def test_sessions_are_scoped_by_user(make):
    agent, llm, _, _ = make([agent_reply("final_answer", answer="noted"), agent_reply("final_answer", answer="?")])
    agent.chat("alice", "shared-id", "My code word is ZEBRA")
    agent.chat("bob", "shared-id", "What did I say?")
    assert "ZEBRA" not in "\n".join(m["content"] for m in llm.calls[1])
    assert [m["role"] for m in llm.calls[1]] == ["system", "user"]


def test_history_is_replayed_and_expires_when_idle(make, clock):
    agent, llm, _, _ = make([agent_reply("final_answer", answer="one"), agent_reply("final_answer", answer="two"),
                             agent_reply("final_answer", answer="three")])
    agent.chat("alice", "s", "first")
    agent.chat("alice", "s", "second")
    assert [(m["role"], m["content"]) for m in llm.calls[1][1:]] == [("user", "first"), ("assistant", "one"),
                                                                     ("user", "second")]
    clock.iso = (datetime.fromisoformat(clock.iso) + timedelta(minutes=31)).isoformat()
    agent.chat("alice", "s", "third")
    assert [m["role"] for m in llm.calls[2]] == ["system", "user"]
    assert [h["content"] for h in agent.history("alice", "s")] == ["third", "three"]
