from collections import Counter
from pathlib import Path
from upgrade_assistant.ingestion.fields import extract_symbols
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries

names = set()
for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        for e in split_entries(b):
            names.update(extract_symbols(e.raw_text))

first = Counter(n.split(".")[0] for n in names if not n.startswith("sklearn."))
for seg, count in first.most_common():
    print(f"{seg:25} {count}")