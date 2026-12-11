from pathlib import Path
import pytest

from upgrade_assistant.ingestion.sklearn_parser import split_releases,split_entries,ReleaseBlock

RAW = Path("data/raw/sklearn")

EXPECTED =  {
    "1.3.0", "1.3.1", "1.3.2",
    "1.4.0", "1.4.1", "1.4.2",
    "1.5.0", "1.5.1", "1.5.2",
}
@pytest.mark.skipif(not RAW.exists(), reason="run scripts/fetch_sklearn.py first")
def test_finds_excatly_the_expected_releases():
    found=[]
    for f in sorted(RAW.glob("v*.rst")):
        found += [b.version for b in split_releases(f.read_text(encoding="utf-8"))]
    assert sorted(found) == sorted(EXPECTED)


def test_split_entries_synthetic():
    block = ReleaseBlock("1.4.0", "January 2024", [
        "Changed models", "--------------", "",
        "Intro paragraph.", "",
        "- |Fix| :func:`foo` now works", "  across lines.", "",
        "- |API| :class:`Bar` is deprecated.", "",
        "Other", "-----", "",
        "- |Feature| :class:`Baz` added.",
    ])
    es = split_entries(block)

    assert len(es) == 3
    assert [e.section for e in es] == ["Changed models", "Changed models", "Other"]
    assert es[0].lines == ["- |Fix| :func:`foo` now works", "  across lines."]
    assert es[1].lines == ["- |API| :class:`Bar` is deprecated."]
    assert es[2].lines == ["- |Feature| :class:`Baz` added."]