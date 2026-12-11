import numpy as np

from upgrade_assistant.evaluation.metrics import score_row
from upgrade_assistant.retrieval.search import search
from upgrade_assistant.schemas.change_entry import ChangeEntry, ChangeKind
from upgrade_assistant.storage.index import Index


def rec(eid, version):
    return ChangeEntry(entry_id=eid, version=version, kind=ChangeKind.FIX, text="t")


RECS = {"a": rec("a", "1.3.0"), "b": rec("b", "1.4.0"), "c": rec("c", "1.5.0")}
VECS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
INDEX = Index(["a", "b", "c"], VECS, "fake", False)


def embed(texts):
    return np.array([[1.0, 0.0]] * len(texts))


def test_ranks_by_similarity():
    assert [i for i, _ in search("q", INDEX, RECS, embed, k=3)] == ["a", "b", "c"]


def test_k_limits_results():
    assert len(search("q", INDEX, RECS, embed, k=2)) == 2


def test_version_filter_is_inclusive_and_applied_before_ranking():
    got = search("q", INDEX, RECS, embed, k=3, min_version="1.4.0", max_version="1.5.0")
    assert [i for i, _ in got] == ["b", "c"]


def test_filter_that_matches_nothing_returns_empty():
    assert search("q", INDEX, RECS, embed, k=3, min_version="2.0.0") == []


def test_score_row():
    assert score_row(["x", "y"], ["z", "y", "q"]) == (1, 2, 2)
    assert score_row(["x"], ["z"]) == (0, 1, None)
    assert score_row([], ["z"]) == (0, 0, None)