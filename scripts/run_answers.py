import json

from upgrade_assistant.generation.answer import answer_question, gemini_generator
from upgrade_assistant.ingestion.build import load_records
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.storage.index import EMBED_MODEL, load_embedder, load_index

rows = [json.loads(l) for l in open("data/golden/golden.jsonl", encoding="utf-8") if l.strip()]
by_id = {r.entry_id: r for r in load_records()}
index = load_index("data/processed/index_selective", expected_model=EMBED_MODEL)
bm25, embed, gen = build_bm25(by_id, index), load_embedder(), gemini_generator()

for n, row in enumerate(rows, 1):
    k = 30 if row["type"] == "list" else 8
    out = answer_question(row["q"], index, bm25, by_id, embed, gen, k=k,
                          min_version=row.get("min_version"), max_version=row.get("max_version"))
    cited = {r.entry_id for r in out.citations}
    rel = set(row["relevant"])
    print(f"\n#{n} [{row['type']}] {row['q']}")
    if row["type"] == "out_of_scope":
        print(f"   refused correctly: {not out.answerable}")
    else:
        print(f"   answerable={out.answerable} cited={len(cited)} "
              f"of which labeled relevant={len(cited & rel)} | relevant retrieved="
              f"{len(rel & set(out.retrieved))}/{len(rel)}")
    print("   " + " ".join(out.text.split())[:300])