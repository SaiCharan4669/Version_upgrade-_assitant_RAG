from pathlib import Path
from upgrade_assistant.ingestion.fields import extract_symbols
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries

names = set()
for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        for e in split_entries(b):
            names.update(extract_symbols(e.raw_text))

prefixed = {n for n in names if n.startswith("sklearn.")}
both = sorted(n for n in prefixed if n[len("sklearn."):] in names)

print("distinct names:", len(names), "| prefixed:", len(prefixed))
print("written BOTH ways:", len(both))
print(both[:10])
print("prefixed only:", sorted(prefixed - {"sklearn." + n for n in names})[:10])