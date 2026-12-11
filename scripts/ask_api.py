import argparse
import os
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--min", dest="lo")
ap.add_argument("--max", dest="hi")
a = ap.parse_args()

url = os.environ.get("API_URL", "http://127.0.0.1:8765").rstrip("/") + "/ask"
body = {"question": a.question}
if a.lo:
    body["min_version"] = a.lo
if a.hi:
    body["max_version"] = a.hi

start = time.perf_counter()
r = requests.post(url, json=body, timeout=90)
print(f"HTTP {r.status_code} in {time.perf_counter() - start:.1f}s")
data = r.json()
if r.status_code != 200:
    raise SystemExit(data)

print("\n" + data["answer"])
if data["reason"]:
    print(f"\n(refused: {data['reason']})")
if data["sources"]:
    print("\nSources:")
for s in data["sources"]:
    print(f"  - {s['entry_id']}  v{s['version']}  {s['source_url'] or ''}")