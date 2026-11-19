"""Cited answering: citation parsing, the number check, refusal and withholding, with scripted model replies."""
import pytest

from wpa.index import Retriever
from wpa.llm import ScriptedLLM
from wpa.qa import QAPipeline, citation_labels, is_not_found, strip_citations, unsupported_numbers

Q = "When does the on-call rotation change?"


def oncall_uid(demo_messages):
    return next(m.uid for m in demo_messages if m.subject == "On-call handover notes")


def pipeline(demo_index, replies, **kw):
    llm = ScriptedLLM(replies)
    return QAPipeline(Retriever(demo_index), llm, **kw), llm


def test_citation_parsing():
    assert citation_labels("A [S1][S3]. B [S2, S4]; C [S1]") == [1, 3, 2, 4]
    assert citation_labels("no citations (S1)") == []
    assert strip_citations("a [S1] b [S2, S3]") == "a   b  "


def test_number_check_normalises_leading_zeros():
    assert unsupported_numbers("Released 2.9.0 on 8 April [S1]", "date 2024-04-08 version 2.9.0") == []
    assert unsupported_numbers("3 votes", "two votes") == ["3"]


def test_people_ids_are_not_numbers():
    assert unsupported_numbers("P-669961 voted 3 times [S1]", "votes: 3") == []
    assert unsupported_numbers("It was 123456 [S1].", "sent by P-123456") == ["123456"]


def test_not_found_anywhere_in_the_reply():
    assert is_not_found("NOT_FOUND") and is_not_found("The sources do not say. NOT_FOUND")
    assert is_not_found("not found") and not is_not_found("Found it [S1].")


def test_answer_with_a_valid_citation_is_shown(demo_index, demo_messages):
    qa, llm = pipeline(demo_index, ["The rotation changes every Monday at 09:00 [S1]."])
    ans = qa.ask(Q)
    assert ans.status == "answered" and ans.citations == [oncall_uid(demo_messages)]
    prompt = llm.calls[0][1]["content"]
    assert prompt.startswith("SOURCES:\n[S1] 2026-11-12 | ") and prompt.endswith(f"QUESTION: {Q}")
    assert ans.public()["answer"] == "The rotation changes every Monday at 09:00 [S1]."


def test_citing_a_source_that_was_not_supplied_is_withheld(demo_index):
    ans = pipeline(demo_index, ["It changes weekly [S9]."])[0].ask(Q)
    assert ans.status == "withheld" and "[9]" in ans.reason and ans.public()["answer"] is None


def test_missing_citation_gets_one_retry(demo_index, demo_messages):
    qa, llm = pipeline(demo_index, ["It changes on Mondays.", "It changes on Mondays."])
    ans = qa.ask(Q)
    assert ans.status == "withheld" and ans.reason == "the answer cites no source" and len(llm.calls) == 2
    qa, llm = pipeline(demo_index, ["It changes on Mondays.", "It changes on Mondays [S1]."])
    ans = qa.ask(Q)
    assert ans.status == "answered" and len(ans.calls) == 2
    assert llm.calls[1][-1]["content"].startswith("Rewrite the answer and cite")


def test_not_found_is_a_refusal(demo_index):
    ans = pipeline(demo_index, ["The sources do not say. NOT_FOUND"])[0].ask(Q)
    assert ans.status == "refused" and ans.citations == []


def test_a_number_missing_from_the_cited_source_is_withheld(demo_index):
    ans = pipeline(demo_index, ["The rotation changes every Monday at 10:00 [S1]."])[0].ask(Q)
    assert ans.status == "withheld" and ans.reason == "numbers not found in the cited sources: ['10']"


def test_similarity_floor_refuses_without_calling_the_model(demo_index):
    qa, llm = pipeline(demo_index, ["unused"], min_sim=1.01)
    ans = qa.ask(Q)
    assert ans.status == "refused" and llm.calls == [] and ans.top_sim < 1.01


def test_model_failure_is_reported_not_raised(demo_index):
    ans = pipeline(demo_index, [])[0].ask(Q)
    assert ans.status == "error" and "no reply left" in ans.reason


@pytest.mark.parametrize("reply", ["It changes every Monday [S1][S2].", "It changes every Monday [S1, S2]."])
def test_several_citations_map_to_message_ids_in_order(demo_index, reply):
    ans = pipeline(demo_index, [reply])[0].ask(Q)
    assert ans.status == "answered"
    assert ans.citations == list(dict.fromkeys([ans.sources[0]["message"], ans.sources[1]["message"]]))


def test_citing_one_past_the_last_supplied_source_is_withheld(demo_index):
    # added in review 2026-11-19: with two sources supplied, [S3] is just out of range
    qa, llm = pipeline(demo_index, ["It changes weekly [S3]."], k=2)
    ans = qa.ask(Q)
    prompt = llm.calls[0][1]["content"]
    assert "[S1]" in prompt and "[S2]" in prompt and "[S3]" not in prompt
    assert ans.status == "withheld" and "[3]" in ans.reason
