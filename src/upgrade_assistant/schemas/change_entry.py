from enum import StrEnum
import hashlib
import re
from packaging.version import Version
from pydantic import BaseModel,Field,HttpUrl,field_validator

_RELEASE_RE = re.compile(r"\d+\.\d+\.\d+")


class ChangeKind(StrEnum):
    MAJOR_FEATURE = 'majorfeature'
    FEATURE = 'feature'
    ENHANCEMENT = 'enhancement'
    EFFICIENCY = 'efficiency'
    FIX = 'fix'
    API= 'api'
    OTHER = 'other'
    
    
_LABEL_TO_KIND = {
    'majorfeature': ChangeKind.MAJOR_FEATURE,
    'feature' : ChangeKind.FEATURE,
    'enhancement':ChangeKind.ENHANCEMENT,
    'efficiency': ChangeKind.EFFICIENCY,
    'fix' : ChangeKind.FIX,
    'api' : ChangeKind.API,
    
}

def normalize_kind(raw_label:str | None) -> ChangeKind:
    if not raw_label:
        return ChangeKind.OTHER
    return _LABEL_TO_KIND.get(raw_label.strip().lower(),ChangeKind.OTHER)

def make_entry_id(version :str,raw_text:str)->str:
    digest = hashlib.sha1(raw_text.encode('utf-8')).hexdigest()[:10]
    return f'sklearn:{version}:{digest}'


class ChangeEntry(BaseModel):
    entry_id : str
    package : str ='scikit-learn'
    version : str
    released_month : str | None = None
    kind : ChangeKind
    raw_label : str | None=None
    extra_labels : list[str]=Field(default_factory=list)
    section : str | None = None
    symbols : list[str]=Field(default_factory=list) # list storing code ref
    text : str = Field(min_length=1)   # desciption text that it cannot  be empty
    pr_numbers: list[int] = Field(default_factory=list)
    source_url : HttpUrl | None = None
    
    # custom check
    @field_validator('version')
    @classmethod
    def version_must_be_release(cls,v:str)->str:
        if not _RELEASE_RE.fullmatch(v):
            raise ValueError(f'not a three-part release version: {v!r}')
        Version(v)
        return v
        
    
    