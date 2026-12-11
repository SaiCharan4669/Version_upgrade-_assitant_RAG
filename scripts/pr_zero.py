from pathlib import Path
from upgrade_assistant.ingestion.fields import extract_pr_numbers
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries

for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        for e in split_entries(b):
            if not extract_pr_numbers(e.raw_text):
                print(b.version, "|", e.section)
                print(e.raw_text)