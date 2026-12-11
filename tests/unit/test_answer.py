import json

import numpy as np

from upgrade_assistant.generation.answer import (
    NOT_FOUND, answer_question, build_prompt, parse_response,
)
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.schemas.change_entry import ChangeEntry, ChangeKind
from upgrade_assistant.storage.index import Index


def rec(eid, version, text):
    return ChangeEntry(entry_id=eid, version=version, kind=ChangeKind.FIX, text=text,
                       pr_numbers=[7])


RECS = {"a": rec("a", "1.3.0", "roc curve display"), "b": rec("b", "1.4.0", "kmeans sparse")}
INDEX = Index(["a", "b"], np.eye(2, dtype=np.float32), "fake", "none")
BM = build_bm25(RECS, INDEX)


def embed(texts):
    return np.array([[1.0, 0.0]] * len(texts))


def ask(generate, **kw):
    return answer_question("roc", INDEX, BM, RECS, embed, generate, **kw)


def reply(**fields):
    return lambda system, user: json.dumps(fields)


def test_grounded_answer_returns_cited_records():
    out = ask(reply(answerable=True, answer="It changed.", citations=["a"]))
    assert out.answerable and out.text == "It changed."
    assert [r.entry_id for r in out.citations] == ["a"]


def test_model_refusal_becomes_not_found():
    out = ask(reply(answerable=False, answer="", citations=[]))
    assert not out.answerable and out.text == NOT_FOUND


def test_fabricated_citation_is_dropped():
    out = ask(reply(answerable=True, answer="x", citations=["zzz", "b"]))
    assert [r.entry_id for r in out.citations] == ["b"]


def test_answer_with_only_fabricated_citations_is_refused():
    out = ask(reply(answerable=True, answer="x", citations=["zzz"]))
    assert not out.answerable and out.reason == "no valid citations"


def test_malformed_output_is_refused():
    out = ask(lambda system, user: "not json at all")
    assert not out.answerable and out.reason == "unparseable model output"


def test_json_inside_code_fence_still_parses():
    assert parse_response('```json\n{"answerable": true}\n```') == {"answerable": True}


def test_no_retrieved_records_never_calls_the_model():
    def boom(system, user):
        raise AssertionError("model should not be called")
    out = ask(boom, min_version="2.0.0")
    assert not out.answerable and out.reason == "no records retrieved"


def test_prompt_contains_ids_and_question():
    p = build_prompt("why?", [RECS["a"]])
    assert "[a]" in p and "QUESTION: why?" in p and "version 1.3.0" in p