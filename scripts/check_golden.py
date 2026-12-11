import json
from upgrade_assistant.ingestion.build import load_records

ids = {r.entry_id for r in load_records()}
for i, line in enumerate(open("data/golden/golden.jsonl", encoding="utf-8"), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    missing = [x for x in row["relevant"] if x not in ids]
    print(i, row["type"], len(row["relevant"]), "relevant", "| MISSING IDS:" if missing else "| ok", missing or "")