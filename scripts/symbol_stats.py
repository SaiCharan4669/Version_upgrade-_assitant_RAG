from pathlib import Path
from upgrade_assistant.ingestion.fields import extract_symbols
from upgrade_assistant.ingestion.sklearn_parser import split_releases, split_entries

entries = with_symbols = names = prefixed = 0
odd = []
for f in sorted(Path("data/raw/sklearn").glob("v*.rst")):
    for b in split_releases(f.read_text(encoding="utf-8")):
        for e in split_entries(b):
            syms = extract_symbols(e.raw_text)
            entries += 1
            with_symbols += bool(syms)
            names += len(syms)
            prefixed += sum(s.startswith("sklearn.") for s in syms)
            odd += [s for s in syms if " " in s or "<" in s]

print("entries:", entries, "| with symbols:", with_symbols)
print("names:", names, "| starting with 'sklearn.':", prefixed)
print("odd names (space or '<'):", odd[:10])