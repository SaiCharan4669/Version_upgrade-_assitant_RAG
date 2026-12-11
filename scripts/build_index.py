from upgrade_assistant.ingestion.build import load_records
from upgrade_assistant.storage.index import EMBED_MODEL, build_index, load_embedder, save_index

VARIANTS = {"text_only": "none", "with_section": "all", "selective": "unlabeled"}

records = load_records()
embed = load_embedder()

for name, mode in VARIANTS.items():
    idx = build_index(records, embed, EMBED_MODEL, mode)
    save_index(idx, f"data/processed/index_{name}")
    print(f"{name:13} mode={mode:10} vectors={idx.vectors.shape}")