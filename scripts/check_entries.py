from pathlib import Path
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries

total = labeled = 0
for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        es = split_entries(b)
        lab = sum(1 for e in es if e.lines[0].startswith("- |"))
        total += len(es)
        labeled += lab
        print(f"{b.version:7} {str(b.released_month):16} entries={len(es):3} labeled={lab:3}")
print("TOTAL", total, "LABELED", labeled)