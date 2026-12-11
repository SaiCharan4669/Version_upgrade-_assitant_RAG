import json

import numpy as np
from fastapi.testclient import TestClient

from upgrade_assistant.api.app import Components, create_app
from upgrade_assistant.generation.answer import NOT_FOUND
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.schemas.change_entry import ChangeEntry, ChangeKind
from upgrade_assistant.storage.index import Index


def rec(eid, version, text):
    return ChangeEntry(entry_id=eid, version=version, kind=ChangeKind.FIX, text=text,
                       pr_numbers=[7], source_url="https://github.com/scikit-learn/scikit-learn/pull/7")


RECS = {"a": rec("a", "1.3.0", "roc curve display"), "b": rec("b", "1.4.0", "kmeans sparse")}
INDEX = Index(["a", "b"], np.eye(2, dtype=np.float32), "fake", "none")
BM = build_bm25(RECS, INDEX)


def embed(texts):
    return np.array([[1.0, 0.0]] * len(texts))


def client(generate):
    return TestClient(create_app(Components(INDEX, BM, RECS, embed, generate)))


def reply(**fields):
    return lambda system, user: json.dumps(fields)


def test_health():
    r = client(reply()).get("/health")
    assert r.status_code == 200
    assert r.json()["records"] == 2 and r.json()["index_model"] == "fake"


def test_grounded_answer_returns_sources():
    r = client(reply(answerable=True, answer="It changed.", citations=["a"])).post(
        "/ask", json={"question": "roc"})
    body = r.json()
    assert r.status_code == 200 and body["answerable"] is True
    assert body["answer"] == "It changed."
    assert body["sources"][0]["entry_id"] == "a"
    assert body["sources"][0]["source_url"].endswith("/pull/7")


def test_refusal_is_a_normal_response_with_a_reason():
    r = client(reply(answerable=False, answer="", citations=[])).post("/ask", json={"question": "roc"})
    body = r.json()
    assert r.status_code == 200 and body["answerable"] is False
    assert body["answer"] == NOT_FOUND and body["sources"] == []
    assert body["reason"] == "model judged the records insufficient"


def test_bad_version_format_is_rejected():
    r = client(reply()).post("/ask", json={"question": "roc", "min_version": "1.4"})
    assert r.status_code == 422


def test_inverted_range_is_rejected():
    r = client(reply()).post("/ask", json={"question": "roc", "min_version": "1.5.0", "max_version": "1.3.0"})
    assert r.status_code == 422


def test_too_short_question_is_rejected():
    assert client(reply()).post("/ask", json={"question": "  a "}).status_code == 422


def test_model_failure_is_502_and_leaks_nothing():
    def broken(system, user):
        raise RuntimeError("secret-key-123")

    r = client(broken).post("/ask", json={"question": "roc"})
    assert r.status_code == 502
    assert "secret-key-123" not in r.text


def test_no_records_in_range_never_calls_the_model():
    calls = []

    def gen(system, user):
        calls.append(1)
        return "{}"

    r = client(gen).post("/ask", json={"question": "roc", "min_version": "2.0.0"})
    assert r.status_code == 200 and r.json()["reason"] == "no records retrieved"
    assert calls == []
    
def test_absurdly_long_version_is_rejected():
    r = client(reply()).post("/ask", json={"question": "roc", "min_version": "1" * 50 + ".0.0"})
    assert r.status_code == 422