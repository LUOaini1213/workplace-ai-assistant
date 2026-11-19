"""The rule-based stub reads the same prompts as a model; these are its rules on hand-made prompts."""
import json

from wpa import stub_rules as S

QA = ("SOURCES:\n[S1] 2024-01-01 | P-000001 | Lunch\nThe cafeteria opens at noon.\n\n"
      "[S2] 2024-01-02 | P-000002 | Release vote\nThe release vote passed with three votes. Thanks all.\n\n"
      "QUESTION: {q}")


def test_qa_picks_the_source_with_most_shared_words():
    assert S.qa(QA.format(q="Did the release vote pass?")) == "The release vote passed with three votes. [S2]"
    assert S.qa(QA.format(q="What is the weather?")) == "NOT_FOUND"


def test_digest_rules():
    user = ("Participants: P-000001, P-000002\n\n[M1] 2024-01-01 | P-000001 | Vote\n"
            "We agreed to ship on Friday. I will write the notes.\n\n"
            "[M2] 2024-01-02 | P-000002 | Re: Vote\nCan you share the slides?")
    out = json.loads(S.digest(user))
    assert out["summary"] == "We agreed to ship on Friday."
    assert out["decisions"] == [{"text": "We agreed to ship on Friday.", "evidence": ["M1"]}]
    assert out["action_items"] == [
        {"task": "I will write the notes.", "owner": "P-000001", "evidence": ["M1"]},
        {"task": "Can you share the slides?", "owner": "unassigned", "evidence": ["M2"]}]


def test_date_and_time_parsing():
    assert S._date("on 3 December 2026") == "2026-12-03" and S._date("due 2026-12-05") == "2026-12-05"
    assert S._date("4 Dec") == "2026-12-04" and S._date("Dec 4") is None
    assert [S._time(t) for t in ("11 am", "12 pm", "12 am", "3:30 pm", "14:30", "noon")] == \
        ["11:00", "12:00", "00:00", "15:30", "14:30", None]
    assert S._add_minutes("23:45", 30) == "00:15"


def test_agent_uses_memory_for_my_preferred_time():
    system = "TASK: agent_step\nMemory notes about this user:\n- My preferred time is 3 pm\nTools:\n- ..."
    msg = [{"role": "system", "content": system},
           {"role": "user", "content": "Book a 30 minute sync with bob on 4 Dec at my preferred time about budget"}]
    out = json.loads(S.respond(system, msg))
    assert out == {"action": "call_tool", "tool": "calendar.create_event",
                   "arguments": {"title": "budget", "start": "2026-12-04T15:00:00+08:00",
                                 "end": "2026-12-04T15:30:00+08:00", "attendees": ["bob"]}}


def test_agent_turns_tool_results_into_an_answer():
    system = "TASK: agent_step\nMemory notes about this user:\n(none)\nTools:\n"
    out = json.loads(S.respond(system, [{"role": "user", "content": "TOOL_RESULT docs.search\n{\"results\": []}"}]))
    assert out == {"action": "final_answer", "answer": 'Here is what I found: docs.search {"results": []}'}
    assert S.respond("something else", []) == ""
