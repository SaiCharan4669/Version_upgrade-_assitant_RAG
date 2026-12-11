from pathlib import Path

import pytest

from upgrade_assistant.ingestion.build import build_records, load_records
from upgrade_assistant.ingestion.sklearn_parser import ReleaseBlock
from upgrade_assistant.schemas.change_entry import ChangeKind

RAW = Path("data/raw/sklearn")


def test_record_fields_from_a_two_tag_entry():
    block = ReleaseBlock("1.4.0", "January 2024", [
        "Changed models", "--------------", "",
        "- |Enhancement| |Fix| :class:`cluster.OPTICS` fixed. :pr:`1` :pr:`2` by :user:`A <a>`.",
    ])
    r = build_records([block])[0]
    assert r.kind == ChangeKind.ENHANCEMENT
    assert r.raw_label == "Enhancement"
    assert r.extra_labels == ["Fix"]
    assert r.symbols == ["sklearn.cluster.OPTICS"]
    assert r.pr_numbers == [1, 2]
    assert str(r.source_url) == "https://github.com/scikit-learn/scikit-learn/pull/1"
    assert r.section == "Changed models"
    assert r.released_month == "January 2024"


def test_unlabeled_entry_becomes_other():
    block = ReleaseBlock("1.4.0", None, [
        ":mod:`sklearn.cluster`", "----------------------", "",
        "- :class:`cluster.KMeans` in :pr:`3` by :user:`A <a>`;",
    ])
    r = build_records([block])[0]
    assert r.kind == ChangeKind.OTHER
    assert r.raw_label is None
    assert r.symbols == ["sklearn.cluster.KMeans"]


def test_duplicates_collapse_and_prefer_module_section():
    entry = "- |Fix| :func:`utils.foo` fixed. :pr:`9` by :user:`A <a>`."
    a = ReleaseBlock("1.3.0", None, [
        "Changed models", "--------------", "", entry, "",
        ":mod:`sklearn.utils`", "--------------------", "", entry,
    ])
    b = ReleaseBlock("1.3.0", None, [
        ":mod:`sklearn.utils`", "--------------------", "", entry, "",
        "Changed models", "--------------", "", entry,
    ])
    for block in (a, b):
        recs = build_records([block])
        assert len(recs) == 1
        assert recs[0].section == ":mod:`sklearn.utils`"


@pytest.mark.skipif(not RAW.exists(), reason="run scripts/fetch_sklearn.py first")
def test_real_files_records():
    recs = load_records(RAW)
    assert len(recs) == 394                              # 396 entries minus 2 repeats
    assert len({r.entry_id for r in recs}) == 394        # every ID unique
    assert sum(r.kind == ChangeKind.OTHER for r in recs) == 40
    assert sum(r.raw_label is not None for r in recs) == 354