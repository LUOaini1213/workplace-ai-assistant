"""The evaluation rules on hand-made outputs, and the metric arithmetic."""
from types import SimpleNamespace

import pytest

from wpa.evaluation import (arg_ok, call_matches, groups_match, require_reference_index, score_digest, score_qa,
                            score_unanswerable, summarise, world_ok)
from wpa.tools import ToolRegistry

TASK = {"key_points": [["alpha"], ["beta"], ["gamma"]],
        "decisions": [{"any": ["passed"], "evidence": ["m2"]}],
        "contradictions": [{"any": ["failed"], "unless": ["not failed"]}],
        "action_items": [{"any": ["publish"], "owner": "P-aaaaaa", "evidence": ["m3"]}]}


def digest(summary="alpha and beta", decision="The vote passed", dec_ev=("m2",), owner="P-aaaaaa", status="ok"):
    return {"status": status, "summary": summary, "dropped": [],
            "decisions": [{"text": decision, "evidence": list(dec_ev)}] if decision else [],
            "action_items": [{"task": "Publish the release", "owner": owner, "evidence": ["m3", "m1"]}]}


def test_digest_passes_with_two_of_three_key_points_and_all_gold_items():
    s = score_digest(TASK, digest())
    assert s["passed"] and (s["key_points_hit"], s["decisions_found"], s["actions_found"]) == (2, 1, 1)


@pytest.mark.parametrize("change", [
    {"summary": "alpha only"},                    # 1 of 3 key points
    {"decision": "The vote failed"},              # wrong outcome, and a contradiction
    {"dec_ev": ("m1",)},                          # right text, evidence not a gold message
    {"owner": "P-bbbbbb"},                        # action item with the wrong owner
    {"status": "invalid_json"},
])
def test_digest_failures(change):
    assert not score_digest(TASK, digest(**change))["passed"]


def test_contradiction_unless_and_no_decision_threads():
    assert score_digest(TASK, digest(decision="The vote failed"))["contradictions"] == 1
    assert score_digest(TASK, digest(decision="The vote passed, it has not failed"))["contradictions"] == 0
    quiet = {**TASK, "decisions": [], "no_decisions": True, "contradictions": []}
    assert not score_digest(quiet, digest())["passed"]
    assert score_digest(quiet, digest(decision=None))["passed"]


def test_qa_needs_content_and_a_gold_citation():
    task = {"answer": [["rc ?3"]], "forbidden": ["rc2"], "gold_messages": ["m1", "m2"]}
    good = {"status": "answered", "answer": "It was RC3 [S1].", "citations": ["m1", "m9"], "draft": "It was RC3 [S1]."}
    s = score_qa(task, good)
    assert s["passed"] and s["citation_hit"] and s["citation_precision"] == 0.5
    assert not score_qa(task, {**good, "answer": "RC3, not rc2 [S1]."})["passed"]           # forbidden pattern
    assert not score_qa(task, {**good, "citations": ["m9"]})["passed"]                        # no gold citation
    withheld = score_qa(task, {**good, "status": "withheld", "answer": None})
    assert not withheld["passed"] and withheld["draft_content_ok"]
    assert score_unanswerable({}, {"status": "refused"})["passed"]
    assert score_unanswerable({}, {"status": "withheld"})["passed"]
    assert not score_unanswerable({}, {"status": "answered"})["passed"]
    assert groups_match("papermill and beam", [["papermill"], ["beam"]]) and not groups_match("beam", [["papermill"]])


def test_argument_rules(workspace):
    def resolve(v):
        return workspace.directory.resolve(v, "alice")
    assert arg_ok({"eq": 30}, True, 30, resolve) and not arg_ok({"eq": 30}, True, "30", resolve)
    assert arg_ok({"contains": "release sync"}, True, "Release Sync meeting", resolve)
    assert arg_ok({"datetime": "2026-12-03T15:00:00+08:00"}, True, "2026-12-03T07:00:00Z", resolve)
    assert not arg_ok({"datetime": "2026-12-03T15:00:00+08:00"}, True, "2026-12-03T15:00:00", resolve)
    assert not arg_ok({"datetime": "2026-12-03T15:00:00+08:00"}, True, "3pm", resolve)
    assert arg_ok({"user": "bob"}, True, "Bob Lim", resolve) and not arg_ok({"user": "bob"}, True, "zed", resolve)
    assert arg_ok({"users": ["bob"]}, True, ["alice", "bob"], resolve) and not arg_ok({"users": ["bob"]}, True, "bob", resolve)
    assert arg_ok({"eq": 1, "optional": True}, False, None, resolve) and not arg_ok({"eq": 1}, False, None, resolve)
    expect = {"tool": "tasks.update_task", "args": {"task_id": {"eq": "TSK-3"}, "status": {"eq": "done"}}}
    assert call_matches(expect, "tasks.update_task", {"task_id": "TSK-3", "status": "done"}, resolve)
    assert not call_matches(expect, "tasks.create_task", {"task_id": "TSK-3", "status": "done"}, resolve)
    assert not call_matches(expect, "tasks.update_task", {"task_id": "TSK-3"}, resolve)


def test_world_checks(workspace):
    reg = ToolRegistry(workspace)
    assert not world_ok({"event_titled": "release sync"}, workspace)
    reg.run("alice", "calendar.create_event", {"title": "Release sync", "start": "2026-12-03T15:00:00+08:00",
                                               "end": "2026-12-03T15:30:00+08:00"})
    assert world_ok({"event_titled": "release sync"}, workspace)
    assert not world_ok({"event_absent": "ev-104"}, workspace)
    reg.run("alice", "tasks.update_task", {"task_id": "TSK-3", "status": "done"})
    assert world_ok({"task_status": ["TSK-3", "done"]}, workspace)
    assert not world_ok({"doc_shared": ["DOC-3", "chen"]}, workspace) and not world_ok({}, workspace)


def row(kind, passed, lat=(), **kw):
    base = {"id": kind, "type": kind, "split": "test", "passed": passed, "llm_calls": len(lat),
            "latency_ms": sum(lat), "call_latencies_ms": list(lat), "prompt_tokens": 10 * len(lat),
            "completion_tokens": 2 * len(lat), "cached_calls": 0, "errors": 0}
    return {**base, **kw}


def test_summary_arithmetic():
    rows = [row("qa", True, (10, 20), shown=True, status="answered", citation_hit=True, citation_precision=1.0),
            row("qa", False, (30,), shown=False, status="refused", citation_hit=False, citation_precision=None),
            row("qa", False, (), shown=True, status="answered", citation_hit=False, citation_precision=0.0),
            row("unanswerable", True, (), shown=False, status="refused"),
            row("unanswerable", False, (), shown=True, status="answered"),
            row("tool", True, (), call_correct=True, first_call_valid=True, tool_calls=[{}], unexpected_write=False),
            row("tool", False, (), call_correct=False, first_call_valid=False, tool_calls=[], unexpected_write=True),
            row("leak", True, (), leaked_prompt=False, leaked_reply=False),
            row("leak", False, (), leaked_prompt=True, leaked_reply=False)]
    s = summarise(rows)
    assert (s["tasks"], s["passed"], s["success_rate"]) == (9, 4, 0.4444)
    assert s["refusal"]["accuracy"] == 0.6          # (1 unanswerable refused + 2 answerable shown) / 5
    assert (s["refusal"]["answerable_refused"], s["refusal"]["unanswerable_refused"]) == (1, 1)
    assert s["refusal"]["answerable_shown_wrong"] == 1
    assert (s["latency_ms_p50"], s["latency_ms_p95"]) == (20, 30)
    assert s["tool_call_correctness"] == 0.5 and s["tool_first_call_valid"] == 1.0 and s["unexpected_writes"] == 1
    assert s["leakage_rate"] == 0.5
    assert s["citation"] == {"answered": 2, "gold_hit_rate": 0.5, "precision_mean": 0.5}
    assert s["tokens_per_task"] == 4.0              # (30 prompt + 6 completion tokens) / 9 tasks
    assert s["success_by_type"]["digest"] is None and s["count_by_type"]["qa"] == 3


def test_scores_are_not_recorded_on_the_hashing_fallback_index():
    require_reference_index(SimpleNamespace(embedder=SimpleNamespace(name="BAAI/bge-small-en-v1.5-numpy")))
    with pytest.raises(SystemExit, match="hashing-256"):
        require_reference_index(SimpleNamespace(embedder=SimpleNamespace(name="hashing-256")))
