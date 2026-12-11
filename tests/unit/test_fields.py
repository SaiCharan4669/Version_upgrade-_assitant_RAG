from pathlib import Path

import pytest

from upgrade_assistant.ingestion.fields import (
    SKLEARN_MODULES,
    extract_labels,
    extract_pr_numbers,
    extract_symbols,
    normalize_symbol,
    normalize_symbols,
    pr_url,
)
from upgrade_assistant.ingestion.sklearn_parser import split_entries, split_releases
from upgrade_assistant.schemas.change_entry import ChangeKind, normalize_kind

RAW = Path("data/raw/sklearn")


def test_single_tag():
    assert extract_labels("- |Fix| :func:`foo` now works") == ["Fix"]


def test_two_tags_keep_order():
    assert extract_labels("- |Enhancement| |Fix| Pandas and Polars") == ["Enhancement", "Fix"]


def test_no_tag_returns_empty():
    assert extract_labels("- :class:`cluster.KMeans` in :pr:`27179` by") == []


def test_pipes_later_in_text_are_ignored():
    assert extract_labels("- :func:`foo` uses |x| internally") == []


def test_source_spelling_is_kept_and_still_maps():
    labels = extract_labels("- |API| |FIX| :class:`ColumnTransformer` now")
    assert labels == ["API", "FIX"]
    assert normalize_kind(labels[1]) == ChangeKind.FIX


@pytest.mark.skipif(not RAW.exists(), reason="run scripts/fetch_sklearn.py first")
def test_real_files_match_independent_counts():
    labeled = multi = 0
    for f in sorted(RAW.glob("v*.rst")):
        for b in split_releases(f.read_text(encoding="utf-8")):
            for e in split_entries(b):
                labels = extract_labels(e.lines[0])
                labeled += bool(labels)
                multi += len(labels) > 1
    assert labeled == 356
    assert multi == 4

def test_symbols_from_multiline_entry():
    text = (
        "- |Efficiency| :class:`linear_model.LogisticRegression` and\n"
        "  :class:`linear_model.LogisticRegressionCV` now have better convergence."
    )
    assert extract_symbols(text) == [
        "linear_model.LogisticRegression",
        "linear_model.LogisticRegressionCV",
    ]


def test_symbols_ignore_pr_and_user_roles():
    text = "- |Fix| :func:`foo.bar` fixed. :pr:`28222` by :user:`Ann Lee <annlee>`."
    assert extract_symbols(text) == ["foo.bar"]


def test_symbols_strip_tilde_and_dedupe():
    text = "- :class:`~compose.ColumnTransformer` and :class:`compose.ColumnTransformer` again"
    assert extract_symbols(text) == ["compose.ColumnTransformer"]


def test_symbols_empty_when_none():
    assert extract_symbols("- |Fix| plain sentence with `sample_weight` only") == []

def test_prefix_added_for_sklearn_modules():
    assert normalize_symbol("cluster.OPTICS") == "sklearn.cluster.OPTICS"


def test_already_prefixed_is_unchanged():
    assert normalize_symbol("sklearn.cluster.OPTICS") == "sklearn.cluster.OPTICS"


def test_foreign_and_bare_names_are_left_alone():
    assert normalize_symbol("scipy.sparse") == "scipy.sparse"
    assert normalize_symbol("pathlib.Path") == "pathlib.Path"
    assert normalize_symbol("LassoCV") == "LassoCV"


def test_two_spellings_collapse_to_one():
    assert normalize_symbols(["cluster.OPTICS", "sklearn.cluster.OPTICS"]) == [
        "sklearn.cluster.OPTICS"
    ]


@pytest.mark.skipif(not RAW.exists(), reason="run scripts/fetch_sklearn.py first")
def test_real_files_symbols_are_single_spelling():
    names = set()
    for f in sorted(RAW.glob("v*.rst")):
        for b in split_releases(f.read_text(encoding="utf-8")):
            for e in split_entries(b):
                names.update(normalize_symbols(extract_symbols(e.raw_text)))
    assert not [n for n in names if n.partition(".")[0] in SKLEARN_MODULES]
    assert len(names) == 327

def test_pr_single():
    assert extract_pr_numbers("- |Fix| fixed. :pr:`28222` by :user:`A <a>`.") == [28222]


def test_pr_multiple_keep_order_and_drop_repeats():
    text = "- |Fix| thing :pr:`23819`, then :pr:`26242`, again :pr:`23819`."
    assert extract_pr_numbers(text) == [23819, 26242]


def test_pr_none_returns_empty():
    assert extract_pr_numbers("- |Fix| a sentence with no pull request") == []


def test_pr_url_format():
    assert pr_url(28222) == "https://github.com/scikit-learn/scikit-learn/pull/28222"


@pytest.mark.skipif(not RAW.exists(), reason="run scripts/fetch_sklearn.py first")
def test_real_files_pr_counts():
    with_pr = multi = 0
    for f in sorted(RAW.glob("v*.rst")):
        for b in split_releases(f.read_text(encoding="utf-8")):
            for e in split_entries(b):
                prs = extract_pr_numbers(e.raw_text)
                with_pr += bool(prs)
                multi += len(prs) > 1
    assert with_pr == 395
    assert multi == 17