import numpy as np
from packaging.version import Version

from upgrade_assistant.schemas.change_entry import ChangeEntry
from upgrade_assistant.storage.index import Embedder, Index


def search(question: str, index: Index, records_by_id: dict[str, ChangeEntry],
           embed: Embedder, k: int = 5,
           min_version: str | None = None,
           max_version: str | None = None) -> list[tuple[str, float]]:
    """Top-k (entry_id, score). The version filter applies before ranking, bounds inclusive."""
    q = np.asarray(embed([question])[0], dtype=np.float32)
    scores = index.scores(q).copy()
    lo = Version(min_version) if min_version else None
    hi = Version(max_version) if max_version else None
    for i, eid in enumerate(index.entry_ids):
        v = Version(records_by_id[eid].version)
        if (lo and v < lo) or (hi and v > hi):
            scores[i] = -np.inf
    order = np.argsort(-scores)[:k]
    return [(index.entry_ids[i], float(scores[i])) for i in order if np.isfinite(scores[i])]