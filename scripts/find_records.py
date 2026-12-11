import sys
from upgrade_assistant.ingestion.build import load_records
s
kw = sys.argv[1].lower()
for r in load_records():
    if kw in r.text.lower() or any(kw in s.lower() for s in r.symbols):
        first = " ".join(line.strip() for line in r.text.splitlines())[:110]
        print(r.entry_id, r.version, r.kind.value, "|", first)