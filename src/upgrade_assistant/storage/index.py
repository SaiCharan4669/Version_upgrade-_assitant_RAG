import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from upgrade_assistant.schemas.change_entry import ChangeEntry

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SECTION_MODES = ("none", "all", "unlabeled")
Embedder = Callable[[list[str]], np.ndarray]


def embedding_text(rec: ChangeEntry, section_mode: str) -> str:
    if section_mode not in SECTION_MODES:
        raise ValueError(f"unknown section_mode {section_mode!r}; use one of {SECTION_MODES}")
    wants_heading = section_mode == "all" or (
        section_mode == "unlabeled" and rec.raw_label is None
    )
    if wants_heading and rec.section:
        return f"{rec.section}: {rec.text}"
    return rec.text


def load_embedder(model_name: str = EMBED_MODEL) -> Embedder:
    from sentence_transformers import SentenceTransformer  # imported here so tests don't need it

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    return embed


@dataclass
class Index:
    entry_ids: list[str]
    vectors: np.ndarray
    model_name: str
    section_mode: str

    def scores(self, query_vec: np.ndarray) -> np.ndarray:
        return self.vectors @ query_vec


def build_index(records: list[ChangeEntry], embed: Embedder,
                model_name: str, section_mode: str) -> Index:
    texts = [embedding_text(r, section_mode) for r in records]
    vectors = np.asarray(embed(texts), dtype=np.float32)
    return Index([r.entry_id for r in records], vectors, model_name, section_mode)


def save_index(index: Index, directory: str | Path) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.npy", index.vectors)
    meta = {
        "model_name": index.model_name,
        "section_mode": index.section_mode,
        "entry_ids": index.entry_ids,
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def load_index(directory: str | Path, expected_model: str | None = None) -> Index:
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if expected_model and meta["model_name"] != expected_model:
        raise ValueError(
            f"index was built with {meta['model_name']!r}, not {expected_model!r}"
        )
    # indexes saved before the three modes existed stored a True/False flag
    mode = meta.get("section_mode") or ("all" if meta.get("with_section") else "none")
    return Index(
        entry_ids=meta["entry_ids"],
        vectors=np.load(d / "vectors.npy"),
        model_name=meta["model_name"],
        section_mode=mode,
    )