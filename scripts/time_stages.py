import time

t = time.perf_counter()
from upgrade_assistant.generation.answer import SYSTEM, build_prompt, gemini_generator
from upgrade_assistant.ingestion.build import load_records
from upgrade_assistant.retrieval.bm25 import build_bm25
from upgrade_assistant.retrieval.hybrid import hybrid_search
from upgrade_assistant.storage.index import EMBED_MODEL, load_embedder, load_index


def lap(label, start):
    now = time.perf_counter()
    print(f"{label:30} {now - start:6.2f}s")
    return now


t = lap("imports", t)
by_id = {r.entry_id: r for r in load_records()}
t = lap("load records", t)
index = load_index("data/processed/index_selective", expected_model=EMBED_MODEL)
bm25 = build_bm25(by_id, index)
t = lap("load index + bm25", t)
embed = load_embedder()
t = lap("load embedding model", t)
gen = gemini_generator()
t = lap("create gemini client", t)

q = "What changed in GraphicalLassoCV?"
got = hybrid_search(q, index, bm25, by_id, embed, k=8)
t = lap("retrieval (embed + search)", t)
prompt = build_prompt(q, [by_id[i] for i, _ in got])
print("prompt characters:", len(prompt))
out = gen(SYSTEM, prompt)
t = lap("gemini call", t)
print(out[:200])