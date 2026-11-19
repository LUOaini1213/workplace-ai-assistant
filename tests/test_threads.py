"""Thread digests: prompt budget, evidence mapping, owner checks and JSON repair, with scripted replies."""
import json

from wpa.corpus import Message
from wpa.llm import ScriptedLLM
from wpa.threads import DigestPipeline, thread_prompt


def sync_thread(demo_messages):
    msgs = [m for m in demo_messages if "weekly sync" in m.subject]
    return msgs[0].thread, msgs


def test_evidence_labels_map_to_messages_and_bad_items_are_dropped(demo_messages):
    tid, msgs = sync_thread(demo_messages)
    dana, bob = msgs[0].sender, msgs[1].sender
    reply = {"summary": "The team moved the weekly sync to Thursdays.",
             "decisions": [{"text": "Move the weekly sync to Thursdays at 10:00", "evidence": ["M3"]},
                           {"text": "Invented", "evidence": ["M7"]}],
             "action_items": [{"task": "Update the calendar invite", "owner": dana.upper().replace("P-", "p-"),
                               "evidence": ["[M2]", "M3"]},
                              {"task": "Book a room", "owner": "P-ffffff", "evidence": ["M3"]}]}
    llm = ScriptedLLM([json.dumps(reply)])
    d = DigestPipeline(llm).run(tid, msgs)
    assert d.status == "ok" and d.summary == "The team moved the weekly sync to Thursdays."
    assert d.decisions == [{"text": "Move the weekly sync to Thursdays at 10:00", "evidence": [msgs[2].uid]}]
    assert d.action_items == [
        {"task": "Update the calendar invite", "owner": dana, "evidence": [msgs[1].uid, msgs[2].uid]},
        {"task": "Book a room", "owner": "unassigned", "evidence": [msgs[2].uid]}]
    assert {x.get("kind") for x in d.dropped} == {"decision", "owner"}
    assert f"Participants: {dana}, {bob}" in llm.calls[0][1]["content"]
    assert llm.schemas[0]["required"] == ["summary", "decisions", "action_items"]


def test_evidence_label_formats(demo_messages):
    tid, msgs = sync_thread(demo_messages)
    header = f"[M3] 2026-11-10 | {msgs[2].sender} | {msgs[2].subject}"
    reply = {"summary": "s", "action_items": [],
             "decisions": [{"text": "a", "evidence": [header]}, {"text": "b", "evidence": ["2"]},
                           {"text": "c", "evidence": ["M1, M3"]}, {"text": "d", "evidence": "M2 and M9"},
                           {"text": "e", "evidence": ["M9", "AIM3"]}]}
    d = DigestPipeline(ScriptedLLM([json.dumps(reply)])).run(tid, msgs)
    u = [m.uid for m in msgs]
    assert [x["evidence"] for x in d.decisions] == [[u[2]], [u[1]], [u[0], u[2]], [u[1]]]
    assert d.dropped == [{"reason": "reply does not match the schema; valid parts kept"},   # "M2 and M9" is a string
                         {"kind": "decision", "reason": "no valid evidence", "text": "e",
                          "evidence": "['M9', 'AIM3']"}]


def test_invalid_json_gets_one_retry(demo_messages):
    tid, msgs = sync_thread(demo_messages)
    ok = json.dumps({"summary": "s", "decisions": [], "action_items": []})
    d = DigestPipeline(ScriptedLLM(["not json", ok])).run(tid, msgs)
    assert d.status == "ok" and len(d.calls) == 2
    d = DigestPipeline(ScriptedLLM(["not json", "still not json"])).run(tid, msgs)
    assert d.status == "invalid_json" and d.decisions == [] and len(d.calls) == 2


def test_fenced_json_and_long_summaries(demo_messages):
    tid, msgs = sync_thread(demo_messages)
    long = " ".join(f"w{i}" for i in range(130))
    reply = "```json\n" + json.dumps({"summary": long, "decisions": [], "action_items": []}) + "\n```"
    d = DigestPipeline(ScriptedLLM([reply])).run(tid, msgs)
    assert d.status == "ok" and d.summary.split()[-1] == "..." and len(d.summary.split()) == 121


def test_model_error_leaves_status_error(demo_messages):
    tid, msgs = sync_thread(demo_messages)
    assert DigestPipeline(ScriptedLLM([])).run(tid, msgs).status == "error"


def fake(i: int) -> Message:
    return Message(f"m{i}", f"{i}@x", None, [], "2024-01-01T00:00:00Z", "a@x", "A", "subj", body="",
                   thread="t", sender="P-000000", text=" ".join(["word"] * 50))


def test_prompt_budget_keeps_the_first_and_latest_messages():
    # each block: "[Mi] 2024-01-01 | P-000000 | subj" (6 words) + 50 words = 56 words
    text, labels, omitted = thread_prompt([fake(i) for i in range(1, 6)], max_words_per_message=150,
                                          max_total_words=200)
    assert omitted == 2 and list(labels) == ["M1", "M2", "M3", "M4", "M5"]
    assert "[M1]" in text and "[M2]" not in text and "[M3]" not in text and "[M4]" in text and "[M5]" in text
    assert text.index("[M1]") < text.index("[... 2 messages omitted ...]") < text.index("[M4]")
    _, _, none_omitted = thread_prompt([fake(i) for i in range(1, 6)], max_total_words=1000)
    assert none_omitted == 0
