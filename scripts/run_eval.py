import json

from upgrade_assistant.evaluation.metrics import score_row
from upgrade_assistant.ingestion.build import load_records
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.retrieval.hybrid import bm25_ranking, hybrid_search
from upgrade_assistant.retrieval.search import search
from upgrade_assistant.storage.index import EMBED_MODEL, load_embedder, load_index

rows = [json.loads(l) for l in open("data/golden/golden.jsonl", encoding="utf-8") if l.strip()]
by_id = {r.entry_id: r for r in load_records()}
embed = load_embedder()
VARIANTS = ("text_only", "with_section","selective")
METHODS = ("dense", "bm25", "hybrid")
indexes = {v: load_index(f"data/processed/index_{v}", expected_model=EMBED_MODEL) for v in VARIANTS}
bm25s = {v: build_bm25(by_id, indexes[v]) for v in VARIANTS}


def run(method, v, row, k):
    lo, hi = row.get("min_version"), row.get("max_version")
    idx, bm = indexes[v], bm25s[v]
    if method == "dense":
        return search(row["q"], idx, by_id, embed, k=k, min_version=lo, max_version=hi)
    if method == "bm25":
        return bm25_ranking(row["q"], bm, idx, by_id, k, lo, hi)
    return hybrid_search(row["q"], idx, bm, by_id, embed, k=k, min_version=lo, max_version=hi)


totals = {(v, m): [0, 0] for v in VARIANTS for m in METHODS}

for n, row in enumerate(rows, 1):
    k = 30 if row["type"] == "list" else 5
    print(f"\n#{n} [{row['type']}/{row['style']}] k={k} | {row['q']}")
    for v in VARIANTS:
        parts = []
        for m in METHODS:
            got = run(m, v, row, k)
            if row["type"] == "out_of_scope":
                parts.append(f"{m} top {got[0][1]:.3f}" if got else f"{m} top none")
                continue
            h, t, r = score_row(row["relevant"], [i for i, _ in got])
            parts.append(f"{m} {h}/{t}@{r or '-'}")
            if row["type"] != "list":
                totals[(v, m)][0] += h
                totals[(v, m)][1] += min(t, k)
        print(f"   {v:12} " + " | ".join(parts))

print("\nTotal relevant records found in the top 5, questions 1-6 (second number is the most any method could find):")
for (v, m), (h, c) in totals.items():
    print(f"   {v:12} {m:7} {h}/{c}")