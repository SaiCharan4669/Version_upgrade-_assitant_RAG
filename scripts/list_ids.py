import json
from upgrade_assistant.ingestion.build import load_records

ids = [r.entry_id for r in load_records()
       if r.version == "1.4.0" and r.section == "Support for SciPy sparse arrays"]

print(len(ids), "records")
print(json.dumps({
    "q": "Which estimators and functions gained support for SciPy sparse arrays in 1.4.0?",
    "type": "list", "style": "normal", "relevant": ids,
}))