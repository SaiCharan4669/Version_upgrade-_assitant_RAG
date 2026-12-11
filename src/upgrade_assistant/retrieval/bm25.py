import math
import re
from collections import Counter

import numpy as np

from upgrade_assistant.schemas.change_entry import ChangeEntry
from upgrade_assistant.storage.index import Index, embedding_text

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VERSION_WORD_RE = re.compile(r"\bv?\d+(?:\.\d+)+\b")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def query_tokens(question: str) -> list[str]:
    """Tokens for a keyword query, with version numbers removed (the version filter handles them)."""
    return tokenize(_VERSION_WORD_RE.sub(" ", question))


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / len(self.lens) if docs else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in set(query_tokens):
                f = tf.get(t, 0)
                if f == 0:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                s += self.idf[t] * f * (self.k1 + 1) / norm
            out[i] = s
        return out


def build_bm25(records_by_id: dict[str, ChangeEntry], index: Index) -> BM25:
    """Same text as the embedding variant, in the same order as the index."""
    docs = [tokenize(embedding_text(records_by_id[eid], index.section_mode))
            for eid in index.entry_ids]
    return BM25(docs)