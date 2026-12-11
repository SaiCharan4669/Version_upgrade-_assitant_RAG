from pathlib import Path

from upgrade_assistant.ingestion.fields import (
    extract_labels,
    extract_pr_numbers,
    extract_symbols,
    normalize_symbols,
    pr_url,
)
from upgrade_assistant.ingestion.sklearn_parser import (
    RawEntry,
    ReleaseBlock,
    split_entries,
    split_releases,
)
from upgrade_assistant.schemas.change_entry import (
    ChangeEntry,
    make_entry_id,
    normalize_kind,
)

CHANGED_MODELS = "Changed models"


def build_record(raw: RawEntry) -> ChangeEntry:
    labels = extract_labels(raw.lines[0])
    raw_label = labels[0] if labels else None
    prs = extract_pr_numbers(raw.raw_text)
    return ChangeEntry(
        entry_id=make_entry_id(raw.version, raw.raw_text),
        version=raw.version,
        released_month=raw.released_month,
        kind=normalize_kind(raw_label),
        raw_label=raw_label,
        extra_labels=labels[1:],
        section=raw.section,
        symbols=normalize_symbols(extract_symbols(raw.raw_text)),
        text=raw.raw_text,
        pr_numbers=prs,
        source_url=pr_url(prs[0]) if prs else None,
    )


def build_records(blocks: list[ReleaseBlock]) -> list[ChangeEntry]:
    by_id: dict[str, ChangeEntry] = {}
    for block in blocks:
        for raw in split_entries(block):
            rec = build_record(raw)
            old = by_id.get(rec.entry_id)
            if old is None:
                by_id[rec.entry_id] = rec
            elif old.section == CHANGED_MODELS and rec.section != CHANGED_MODELS:
                by_id[rec.entry_id] = rec        # prefer the module section
    return list(by_id.values())


def load_records(raw_dir: str | Path = "data/raw/sklearn") -> list[ChangeEntry]:
    blocks: list[ReleaseBlock] = []
    for f in sorted(Path(raw_dir).glob("v*.rst")):
        blocks += split_releases(f.read_text(encoding="utf-8"))
    return build_records(blocks)