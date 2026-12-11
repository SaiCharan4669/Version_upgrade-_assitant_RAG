import numpy as np

from upgrade_assistant.retrieval.bm25 import BM25, build_bm25, query_tokens, tokenize
from upgrade_assistant.retrieval.hybrid import hybrid_search, rrf
from upgrade_assistant.schemas.change_entry import ChangeEntry, ChangeKind
from upgrade_assistant.storage.index import Index


def rec(eid, version, text):
    return ChangeEntry(entry_id=eid, version=version, kind=ChangeKind.FIX, text=text)


def test_tokenize_splits_module_paths():
    assert tokenize("linear_model.LogisticRegressionCV") == ["linear", "model", "logisticregressioncv"]


def test_query_tokens_drop_version_numbers_but_keep_other_numbers():
    toks = query_tokens("What changed in CalibratedClassifierCV between 1.3.0 and v1.4.1? n_iter=300")
    assert "calibratedclassifiercv" in toks
    assert "300" in toks
    assert "1" not in toks and "3" not in toks and "4" not in toks


def test_bm25_prefers_documents_containing_the_rare_term():
    docs = [tokenize("roc curve display plot"),
            tokenize("learning curve display plot"),
            tokenize("kmeans fixed")]
    s = BM25(docs).scores(tokenize("roc"))
    assert s[0] > 0 and s[1] == 0 and s[2] == 0


def test_bm25_no_match_is_all_zero():
    assert BM25([tokenize("alpha beta")]).scores(tokenize("zzz")).tolist() == [0.0]


def test_rrf_rewards_agreement_between_lists():
    fused = rrf([["a", "b"], ["b", "c"]])
    assert [i for i, _ in fused] == ["b", "a", "c"]


def test_hybrid_applies_version_filter_to_both_stages():
    recs = {
        "a": rec("a", "1.3.0", "roc curve"),
        "b": rec("b", "1.4.0", "roc curve display"),
        "c": rec("c", "1.5.0", "roc curve everything"),
    }
    index = Index(["a", "b", "c"], np.eye(3, dtype=np.float32), "fake", "none")
    bm = build_bm25(recs, index)

    def embed(texts):
        return np.array([[1.0, 0.0, 0.0]] * len(texts))

    got = hybrid_search("roc", index, bm, recs, embed, k=3, max_version="1.4.0")
    assert {i for i, _ in got} == {"a", "b"}