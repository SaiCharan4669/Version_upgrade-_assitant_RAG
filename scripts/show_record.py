from upgrade_assistant.ingestion.build import load_records

recs = load_records()
print(len(recs), "records")
r = next(r for r in recs if r.extra_labels)          # a two-tag entry
print(r.model_dump_json(indent=2))