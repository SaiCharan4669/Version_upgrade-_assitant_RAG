from collections import Counter
from pathlib import Path
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries
import re

PR_RE = re.compile(r":pr:`(\d+)`")
counts = Counter()
examples = []
for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        for e in split_entries(b):
            prs = PR_RE.findall(e.raw_text)
            counts[len(prs)] += 1
            if len(prs) > 1 and len(examples) < 4:
                examples.append((prs, e.lines[0][:70]))

print("PRs per entry:", sorted(counts.items()))
for e in examples:
    print(e)