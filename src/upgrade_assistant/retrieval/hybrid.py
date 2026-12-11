import numpy as np
from packaging.version import Version

from upgrade_assistant.retrieval.bm25 import BM25, query_tokens
from upgrade_assistant.retrieval.search import search
from upgrade_assistant.schemas.change_entry import ChangeEntry
from upgrade_assistant.storage.index import Embedder, Index


def bm25_ranking(question: str, bm25: BM25, index: Index,
                 records_by_id: dict[str, ChangeEntry], pool: int,
                 min_version: str | None = None,
                 max_version: str | None = None) -> list[tuple[str, float]]:
    s = bm25.scores(query_tokens(question)).copy()
    lo = Version(min_version) if min_version else None
    hi = Version(max_version) if max_version else None
    for i, eid in enumerate(index.entry_ids):
        v = Version(records_by_id[eid].version)
        if (lo and v < lo) or (hi and v > hi):
            s[i] = -np.inf
    order = np.argsort(-s)[:pool]
    return [(index.entry_ids[i], float(s[i])) for i in order if np.isfinite(s[i]) and s[i] > 0]


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, eid in enumerate(ranking, 1):
            scores[eid] = scores.get(eid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def hybrid_search(question: str, index: Index, bm25: BM25,
                  records_by_id: dict[str, ChangeEntry], embed: Embedder,
                  k: int = 5, pool: int = 50,
                  min_version: str | None = None,
                  max_version: str | None = None) -> list[tuple[str, float]]:
    pool = max(pool, k)
    dense = search(question, index, records_by_id, embed, k=pool,
                   min_version=min_version, max_version=max_version)
    keyword = bm25_ranking(question, bm25, index, records_by_id, pool,
                           min_version, max_version)
    fused = rrf([[i for i, _ in dense], [i for i, _ in keyword]])
    return fused[:k]