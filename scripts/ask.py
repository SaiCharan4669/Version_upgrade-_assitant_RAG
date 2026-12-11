import argparse

from upgrade_assistant.generation.answer import answer_question, gemini_generator
from upgrade_assistant.ingestion.build import load_records
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.storage.index import EMBED_MODEL, load_embedder, load_index

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--min", dest="lo")
ap.add_argument("--max", dest="hi")
ap.add_argument("-k", type=int, default=8)
a = ap.parse_args()

by_id = {r.entry_id: r for r in load_records()}
index = load_index("data/processed/index_selective", expected_model=EMBED_MODEL)
out = answer_question(a.question, index, build_bm25(by_id, index), by_id, load_embedder(),
                      gemini_generator(), k=a.k, min_version=a.lo, max_version=a.hi)

print("\n" + out.text)
if out.reason:
    print(f"\n(refused: {out.reason})")
if out.citations:
    print("\nSources:")
for r in out.citations:
    print(f"  - {r.entry_id} v{r.version} {r.source_url or ''}")