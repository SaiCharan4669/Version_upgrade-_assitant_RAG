import json

import numpy as np
import pytest

from upgrade_assistant.schemas.change_entry import ChangeEntry, ChangeKind
from upgrade_assistant.storage.index import (
    build_index,
    embedding_text,
    load_index,
    save_index,
)

HEADING = "Support for SciPy sparse arrays"


def rec(entry_id="a", section=HEADING, text="- :class:`cluster.KMeans` in :pr:`1`",
        raw_label=None):
    return ChangeEntry(entry_id=entry_id, version="1.4.0", kind=ChangeKind.OTHER,
                       section=section, text=text, raw_label=raw_label)


def fake_embed(texts):
    return np.random.default_rng(0).normal(size=(len(texts), 8))


def test_none_and_all_modes():
    r = rec()
    assert embedding_text(r, "none") == r.text
    assert embedding_text(r, "all").startswith(f"{HEADING}: ")


def test_unlabeled_mode_adds_heading_only_to_unlabeled_records():
    unlabeled = rec(raw_label=None)
    labeled = rec(text="- |Fix| :func:`foo` now works.", raw_label="Fix")
    assert embedding_text(unlabeled, "unlabeled").startswith(f"{HEADING}: ")
    assert embedding_text(labeled, "unlabeled") == labeled.text
    assert embedding_text(labeled, "all").startswith(f"{HEADING}: ")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        embedding_text(rec(), "sometimes")


def test_embedding_text_when_record_has_no_section():
    r = rec(section=None)
    assert embedding_text(r, "all") == r.text
    assert embedding_text(r, "unlabeled") == r.text


def test_build_keeps_order_and_shape():
    idx = build_index([rec("a"), rec("b"), rec("c")], fake_embed, "fake-model", "all")
    assert idx.entry_ids == ["a", "b", "c"]
    assert idx.vectors.shape == (3, 8)


def test_save_and_load_roundtrip(tmp_path):
    idx = build_index([rec("a"), rec("b")], fake_embed, "fake-model", "unlabeled")
    save_index(idx, tmp_path)
    back = load_index(tmp_path, expected_model="fake-model")
    assert back.entry_ids == ["a", "b"]
    assert back.section_mode == "unlabeled"
    assert np.allclose(back.vectors, idx.vectors)


def test_model_mismatch_is_refused(tmp_path):
    save_index(build_index([rec()], fake_embed, "model-a", "all"), tmp_path)
    with pytest.raises(ValueError):
        load_index(tmp_path, expected_model="model-b")


def test_legacy_meta_with_flag_still_loads(tmp_path):
    save_index(build_index([rec()], fake_embed, "m", "none"), tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    del meta["section_mode"]
    meta["with_section"] = True
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert load_index(tmp_path).section_mode == "all"