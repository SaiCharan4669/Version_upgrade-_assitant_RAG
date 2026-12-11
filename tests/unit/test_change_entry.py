import pytest
from pydantic import ValidationError

from upgrade_assistant.schemas.change_entry import ChangeEntry,ChangeKind,normalize_kind,make_entry_id
 

def make(**overrides):
    base = dict(entry_id="x", version="1.4.0", kind=ChangeKind.FIX, text="t")
    return ChangeEntry(**{**base, **overrides})


def test_normalize_kind():
    assert normalize_kind("MajorFeature") == ChangeKind.MAJOR_FEATURE
    assert normalize_kind("Fix") == ChangeKind.FIX
    assert normalize_kind("Security") == ChangeKind.OTHER
    assert normalize_kind(None) == ChangeKind.OTHER


@pytest.mark.parametrize("bad", ["banana", "1.4", "v1.4.0", "1.4.0rc1"])
def test_rejects_non_release_versions(bad):
    with pytest.raises(ValidationError):
        make(version=bad)


def test_accepts_release_version():
    assert make(version="1.10.2").version == "1.10.2"


def test_rejects_empty_text():
    with pytest.raises(ValidationError):
        make(text="")
        
def test_extra_labels_default_and_set():
    assert make().extra_labels == []
    assert make(extra_labels=["Fix"]).extra_labels == ["Fix"]


def test_entry_id_is_stable_and_content_based():
    a = "- |Fix| :func:`foo` now works."
    assert make_entry_id("1.4.0", a) == make_entry_id("1.4.0", a)
    assert make_entry_id("1.4.0", a) != make_entry_id("1.4.0", a + " ")
    assert make_entry_id("1.4.0", a) != make_entry_id("1.4.1", a)
    
    
    
def test_pr_numbers_default_and_set():
    assert make().pr_numbers == []
    assert make(pr_numbers=[1, 2]).pr_numbers == [1, 2]